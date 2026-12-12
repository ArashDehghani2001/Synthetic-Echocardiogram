# Latent video diffusion model (LVDM) — private dataset

`train_svd.py` fine-tunes Stable Video Diffusion XT
(`stabilityai/stable-video-diffusion-img2vid-xt`) on the `All_views` studies:
image-to-video from a single conditioning frame, 25 frames at 512×512.
`fineTune.sh` is the SLURM launcher.

This script produced `checkpoint-39500`, the private-dataset checkpoint every
reported result comes from, and is preserved unmodified for that reason. For new
private-dataset work use
`../../../EchoNetDynamic/training/SVD/train_svd_echo_cond.py`, which is a superset
of it — `--dataset_type frames` reads the `All_views` layout through the same
`DummyDataset` class, and `--vae_ckpt` replaces the hardcoded autoencoder path. The
two have not been verified as training-equivalent, so do not substitute one for the
other when reproducing published numbers.

## Run

Dependencies are listed in [`../../../README.md`](../../../README.md#requirements).
`fineTune.sh` is a SLURM batch script — adapt its resource directives and the
environment it loads to your cluster.

```bash
sbatch fineTune.sh
```

which is:

```bash
python train_svd.py \
    --pretrained_model_name_or_path="stabilityai/stable-video-diffusion-img2vid-xt" \
    --base_folder="./all_views" \
    --seed=123 \
    --mixed_precision="fp16" \
    --width=512 --height=512 \
    --num_train_epochs=2000 \
    --num_frames=25 \
    --output_dir="./output_all" \
    --checkpoints_total_limit=10 \
    --gradient_accumulation_steps=4 \
    --resume_from_checkpoint="latest"
```

Resources: 1× A100, 16 GB host memory, 2 days. `--resume_from_checkpoint="latest"`
makes the command idempotent — re-submitting continues the run rather than
restarting it. **Checkpoint 39500 in `./output_all` is the one used for every
private-dataset result**; the other checkpoints from this run are not used.

## Autoencoder

`train_svd.py` loads `./lpips_AE.pth` from a **hardcoded path** (line 718,
`strict=True`), so that file must be in the working directory. Its encoder is
modified, so the latent space differs from stock: the stage-2 LIDM (`../../../LIDM/`,
private command) must be trained against the same autoencoder, and the evaluation
pipeline (`../../../Evaluation/Private dataset/ImageModel.py`) loads it too.

`lpips_AE.pth` is produced by `VAE/VAE.ipynb`, not included here. The runs in
`../VAE/` are a later ch-45 decoder refinement, not this model's autoencoder.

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

## Classifier-free guidance

InstructPix2Pix-style conditioning dropout parameter of 0.1
(`--conditioning_dropout_prob`). Masks derived from one shared uniform draw zero the CLIP image
embedding (`encoder_hidden_states`) and the conditioning latents
(`conditional_latents`). `added_time_ids` is **never** masked, so the fps /
motion-bucket / noise-aug conditioning is not subject to guidance.

## No EF conditioning

This run is unconditional with respect to ejection fraction — `motion_bucket_id`
stays at the constant 127. The private studies have no EF labels; EF control exists
only in the EchoNet pipeline (`../../../EchoNetDynamic/training/SVD/`).

## Manuscript-aligned new runs

The manuscript specifies 45,000 optimizer steps, spatial and temporal blocks, and a constant schedule after 500 warm-up steps. The historical `train_svd.py` is temporal-only; use the maintained `train_svd_echo_cond.py` with `--dataset_type frames --width 512 --height 512 --num_frames 25 --max_train_steps 45000 --gradient_accumulation_steps 4 --per_gpu_batch_size 1 --lr_scheduler constant_with_warmup --lr_warmup_steps 500 --mixed_precision fp16`, a training-only input folder, and an explicit matching `--vae_ckpt` (omit `--condition_on_ef`). This is a new-run configuration, not a verified reproduction of historical weights.
