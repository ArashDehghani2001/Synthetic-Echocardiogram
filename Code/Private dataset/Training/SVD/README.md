# Latent video diffusion model (LVDM) — private dataset (All_views)

`train_svd.py` fine-tunes Stable Video Diffusion XT
(`stabilityai/stable-video-diffusion-img2vid-xt`) on the private `All_views`
studies: image-to-video, conditioned on a single frame, 25 frames at 512×512.
`fineTune.sh` is the SLURM launcher for the one run used in the paper.

> **This file is kept as the historical record.** It is the script that actually
> produced `checkpoint-39500`, the private-dataset checkpoint every reported result
> comes from, so it is preserved unmodified.
>
> It is **not** the maintained version. `../../../EchoNetDynamic/training/SVD/train_svd_echo_cond.py`
> is a superset of it: that script has `--dataset_type frames`, which reads the
> `All_views` layout through the same `DummyDataset` class (whose only differences
> make it more general — `rotate_degrees` is a parameter there instead of a
> hardcoded `180`), and it replaces this script's hardcoded `./lpips_AE.pth` with a
> `--vae_ckpt` flag. New private-dataset work should go there. The two have not been
> verified as training-equivalent, which is why this file still ships.

## Environment

```
module load cuda/11.7.1
conda activate pytorch-cuda       # torch 2.4.1, diffusers 0.32.2
```

## The run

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

Requested resources: 1× A100, 16 GB host memory, 2 days. `--resume_from_checkpoint="latest"`
makes the command idempotent, so re-submitting continues the same run rather than
restarting it. **Checkpoint 39500 in `./output_all` is the one used for every
private-dataset result**; the other checkpoints from this run are not used.

## Autoencoder

`train_svd.py` loads `./lpips_AE.pth` from a **hardcoded path** (line 718,
`strict=True`) over the stock SVD VAE. That checkpoint must be present in the
working directory. It has a modified encoder, so the latent space differs from
stock — the stage-1 LIDM in `../../../LIDM/` (config A) must be trained against the same
autoencoder, and the evaluation pipeline
(`../../../Evaluation/Private dataset/ImageModel.py`) loads it too.

`lpips_AE.pth` is produced by `VAE/VAE.ipynb`, which is not included here. The two
runs in `../VAE/` are a later ch-45 decoder refinement, **not** the autoencoder
this video model was trained with.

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

## Classifier-free guidance

Trained with InstructPix2Pix-style conditioning dropout at probability 0.1
(`--conditioning_dropout_prob`, default 0.1). Three independent Bernoulli masks
drop the CLIP image embedding (`encoder_hidden_states` → zeros) and the
conditioning latents (`conditional_latents` → zeros). `added_time_ids` is **never**
masked, so the fps / motion-bucket / noise-aug conditioning is not subject to
guidance.

## No EF conditioning

This run is unconditional with respect to ejection fraction — `motion_bucket_id`
stays at the constant 127. EF control exists only in the EchoNet pipeline
(`../../../EchoNetDynamic/training/SVD/`, `--condition_on_ef`), because the private
studies have no EF labels.
