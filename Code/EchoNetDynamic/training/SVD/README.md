# Latent video diffusion model (LVDM) — EchoNet-Dynamic

Fine-tunes Stable Video Diffusion XT
(`stabilityai/stable-video-diffusion-img2vid-xt`) on EchoNet-Dynamic:
image-to-video, conditioned on a single frame, **50 frames at 256×256**.

Two scripts, differing only in ejection-fraction control:

| script | launcher | EF control |
|---|---|---|
| `train_svd_echo_cond.py` | `finetune_echo_cond.sh` | yes — `--condition_on_ef` |
| `train_svd_echo.py` | `finetune_echo.sh` | no — `motion_bucket_id` fixed at 127 |

> **`train_svd_echo_cond.py` is the maintained trainer for both datasets.**
> Its `--dataset_type frames` reads the private `All_views` layout (one subfolder of
> image frames per video) through the same `DummyDataset` class the private script
> uses, and `--vae_ckpt` replaces that script's hardcoded autoencoder path. The
> private run is kept at `../../../Private dataset/Training/SVD/train_svd.py` as the
> historical record for `checkpoint-39500`; the two have not been verified as
> training-equivalent, so do not substitute one for the other when reproducing
> published numbers.

## Environment

```
module load cuda/11.7.1
conda activate pytorch-cuda       # torch 2.4.1, diffusers 0.32.2
```

## The run — EF-conditioned

```bash
sbatch finetune_echo_cond.sh
```

which is:

```bash
python train_svd_echo_cond.py \
    --pretrained_model_name_or_path="stabilityai/stable-video-diffusion-img2vid-xt" \
    --base_folder="$DATA_DIR" \
    --dataset_type echonet --echonet_split TRAIN \
    --seed=123 \
    --mixed_precision="fp16" \
    --width=256 --height=256 \
    --num_train_epochs=200 \
    --num_frames=50 \
    --output_dir="./output_echonet_ef" \
    --checkpoints_total_limit=5 \
    --gradient_accumulation_steps=8 \
    --per_gpu_batch_size=1 \
    --rotate_degrees=0 \
    --vae_ckpt="./vae_gan.pth" \
    --num_workers 0 \
    --lr_scheduler=constant_with_warmup \
    --condition_on_ef --ef_scale=3.0 \
    --validation_ef="20,40,60,80"
```

Requested resources: 1× A100, 64 GB host memory, 5 days.

**Dataset staging.** `finetune_echo_cond.sh` copies `./EchoNet` (~7 GB) to
`$TMPDIR` once at job start. Training reads one random clip per sample, and the
shared filesystem stalled intermittently — FFmpeg logged `Stream timeout triggered
after 192500 ms` and the DataLoader died after its retries. Staging costs a couple
of minutes and removes the shared filesystem from the training loop entirely. If
`$TMPDIR` is unset or too small, comment that block out and set
`DATA_DIR="./EchoNet"`; the in-script retry/backoff copes with brief stalls, but
staging is the actual fix.

**Companion unconditional run**, same data, resolution and clip length, for the
EF ablation:

```bash
sbatch finetune_echo.sh      # -> ./output_echonet_spatial_gan
```

## Autoencoder

Both runs load `--vae_ckpt="./vae_gan.pth"` over the stock SVD VAE — a decoder
state dict exported from the `vae_gan_224` run in `../VAE/`. That run froze the
encoder at stock (verified bit-identical), so the latent space is the stock SVD
one, which is what the stage-1 LIDM in `../../../LIDM/` (config B) generates into. Do not
substitute the private pipeline's `lpips_AE.pth`: it has a modified encoder and a
different latent space.

## Objective

EDM (Karras et al. 2022) preconditioning, not epsilon-prediction:

```python
sigmas  = rand_log_normal(shape=[bsz], loc=0.7, scale=1.6)   # P_mean=0.7, P_std=1.6
noisy   = latents + noise * sigmas
timesteps   = 0.25 * sigmas.log()
inp_noisy   = noisy / (sigmas**2 + 1)**0.5

c_out = -sigmas / (sigmas**2 + 1)**0.5
c_skip = 1 / (sigmas**2 + 1)
denoised = model_pred * c_out + c_skip * noisy
weighing = (1 + sigmas**2) * sigmas**-2.0
loss = (weighing * (denoised - latents)**2).mean()
```

The conditioning frame's own noise augmentation is sampled separately,
`rand_log_normal(loc=-3.0, scale=0.5)`, and its value is passed to the model as one
of the `added_time_ids`.

## EF conditioning

With `--condition_on_ef`, each clip's ejection fraction rides in the
**`motion_bucket_id` slot** of `added_time_ids` in place of the constant 127, and
`add_embedding` becomes trainable:

```python
motion_cond = batch["ef"].float() * args.ef_scale      # EF 55 -> 165
added_time_ids = _get_add_time_ids(7, motion_cond, noise_aug_strength, ...)
```

`--ef_scale=3.0` because EF spans roughly 10–80 while stock motion buckets span
0–255, so ×3 puts the real EF range across most of what that embedding was trained
on. `projection_class_embeddings_input_dim = 768 = 3 × 256` confirms three added
time ids: fps (fixed at 7 during training), motion bucket, noise augmentation.

`--validation_ef="20,40,60,80"` sweeps those EF values from **one fixed
conditioning frame** at each validation, writing `step_N_ef_20.gif` …
`ef_80.gif`. If the control has been learned, contraction differs across them
while the anatomy does not.

## Classifier-free guidance

Trained with InstructPix2Pix-style conditioning dropout at probability 0.1
(`--conditioning_dropout_prob`, default 0.1). Independent Bernoulli masks drop the
CLIP image embedding (`encoder_hidden_states` → zeros) and the conditioning latents
(`conditional_latents` → zeros). `added_time_ids` is **never** masked — so EF,
which rides there, is *not* subject to guidance. Raising the CFG scale strengthens
adherence to the conditioning frame, not to the requested EF.
