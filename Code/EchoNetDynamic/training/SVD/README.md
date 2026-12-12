# Latent video diffusion model (LVDM) — EchoNet-Dynamic

Fine-tunes Stable Video Diffusion XT
(`stabilityai/stable-video-diffusion-img2vid-xt`) on EchoNet-Dynamic:
image-to-video from a single conditioning frame, **50 frames at 256×256**.

Two scripts with different trainable parameter selections and ejection-fraction control:

| script | launcher | EF control |
|---|---|---|
| `train_svd_echo_cond.py` | `finetune_echo_cond.sh` | yes — `--condition_on_ef` |
| `train_svd_echo.py` | `finetune_echo.sh` | no — `motion_bucket_id` fixed at 127 |

`train_svd_echo_cond.py` is the maintained trainer for **both** datasets: its
`--dataset_type frames` reads the private `All_views` layout (one subfolder of image
frames per video) through the same `DummyDataset` class, and `--vae_ckpt` replaces
the private script's hardcoded autoencoder path. The private run is kept at
`../../../Private dataset/Training/SVD/train_svd.py` as the script that produced
`checkpoint-39500`; the two have not been verified as training-equivalent, so do not
substitute one for the other when reproducing published numbers.

## Run — EF-conditioned

Dependencies are listed in [`../../../README.md`](../../../README.md#requirements).
The launchers are SLURM batch scripts — adapt their resource directives and the
environment they load to your cluster.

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
    --max_train_steps=20000 \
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

Resources: 1× A100, 64 GB host memory, 5 days.

The companion unconditional run — same data, resolution and clip length, for the EF
ablation — is `sbatch finetune_echo.sh` → `./output_echonet_spatial_gan`.

**Dataset staging.** `finetune_echo_cond.sh` copies `./EchoNet` (~7 GB) to `$TMPDIR`
once at job start. Training reads one random clip per sample, and on a shared
filesystem that stalls: FFmpeg logs `Stream timeout triggered after 192500 ms` and
the DataLoader dies after its retries. Staging costs a couple of minutes and takes
the shared filesystem out of the training loop. If `$TMPDIR` is unset or too small,
comment that block out and set `DATA_DIR="./EchoNet"` — the in-script retry/backoff
copes with brief stalls, but staging is the actual fix.

## Autoencoder

Both runs load `--vae_ckpt="./vae_gan.pth"` over the stock SVD VAE — a decoder state
dict exported from the `vae_gan_224` run in `../VAE/`. That run froze the encoder at
stock, so the latent space is the stock SVD one, which is what the stage-2 LIDM
(`../../../LIDM/`, EchoNet command) generates into. Do not substitute the private
pipeline's `lpips_AE.pth`: modified encoder, different latent space.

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
`rand_log_normal(loc=-3.0, scale=0.5)`, and passed to the model as one of the
`added_time_ids`.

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

`--validation_ef="20,40,60,80"` sweeps those values from **one fixed conditioning
frame** at each validation, writing `step_N_ef_20.gif` … `ef_80.gif`. If the control
has been learned, contraction differs across them while the anatomy does not.

## Classifier-free guidance

InstructPix2Pix-style conditioning dropout parameter of 0.1
(`--conditioning_dropout_prob`). Masks derived from one shared uniform draw zero the CLIP image
embedding (`encoder_hidden_states`) and the conditioning latents
(`conditional_latents`). `added_time_ids` is **never** masked — so EF, which rides
there, is *not* subject to guidance. Raising the CFG scale strengthens adherence to
the conditioning frame, not to the requested EF.

For manuscript-aligned new runs, use `--max_train_steps 20000 --lr_warmup_steps 500 --lr_scheduler constant_with_warmup`. The historical unconditional trainer makes all U-Net parameters trainable; the maintained conditional trainer selects spatial/temporal parameters and optionally `add_embedding`. Existing checkpoint identity must be verified separately.
