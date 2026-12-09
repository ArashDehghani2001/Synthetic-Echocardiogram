# EchoNet-Dynamic — evaluation

Two analyses:

* **FID/FVD** (stages 1–3) — build the real reference pool, generate a synthetic pool,
  score them.
* **Memorization / authenticity** (last section) — the Alaa et al. test against the
  full TRAIN set.

Read `../common/README.md` first: it sets up the patched StyleGAN-V clone and holds the
shared `run_metrics.py`.

```bat
set PYTHONIOENCODING=utf-8
set PY=C:\Users\klabv\.conda\envs\arash\python.exe
```

## Stage 1 — real reference pool

Mirrors `scripts/create_reference_dataset.py` from HReynaud/EchoNet-Synthetic, so the
real and generated sets go through identical preprocessing: decode at 112×112, resample
to 32 fps and take the first 16 frames, greyscale by **channel mean** replicated to 3
channels, write `<out>/<video>/0000.jpg …` at quality 100.

```bat
%PY% prep_reference_dataset.py --frames 16 --output .\data\reference\dynamic_16
```

EchoNet-Dynamic is already 112×112, so **no spatial resampling happens on the real
side at all** — which is the asymmetry to keep in mind, since generated clips come down
from 256. The VAE floor for that asymmetry:

```bat
%PY% prep_reference_dataset.py --frames 16 --roundtrip ^
     --output .\data\reference\dynamic_16_roundtrip
```

pushes each real clip through 112 → 256 → lsinv → 112, i.e. the generated path's
resampling without any generation. `../common/run_metrics.py --floor` scores it.

## Stage 2 — synthetic pool (GPU)

Fully synthetic: the latent DDPM makes the first frame, SVD animates it. No real data
is used at generation time. This is EchoNet-Synthetic's "LIDM Generated Hearts"
setting (their Table 2, Dyn: FID 28.8, FVD16 103.5).

```
DDPM (4x32x32 latent, 250 steps, clip_sample=False, trailing)
  -> decode with the VAE -> 256x256 first frame  (= 112 padded to 128, nearest x2)
  -> SVD (50 steps, sigma_max 100, fps 7, motion 127, noise_aug 0.02, decode_chunk 1)
  -> 50 frames at 256
  -> resample to 16 frames @ 32 fps (np.floor rule, as the reference set)
  -> grey (channel mean), block-average x2, crop 8px -> 112
```

```bat
%PY% generate_synthetic_videos.py --n 3125 --out .\data\generated\echo_16 --device cuda:0
```

Defaults are the configuration used: `--ddpm-unet C:\Users\Arash\ddpm-256pad\unet`,
`--svd-unet …\viewResult\echonet_gan\checkpoint-10000`,
`--vae …\vae_gan_224\checkpoints\vae_epoch_60.pth`, `--seed0 70000`. `--shard N/M`
splits the run across GPUs. 3125 clips × 16 frames = 50 000 frames, which is what
`fid50k_full` consumes.

For the EF-conditioned model add `--ef-range LO HI` (with `--ef-scale 3.0`).

## Stage 3 — score

Either driver works; both call the same StyleGAN-V metrics.

**`evaluate_echo_pools.py`** — the script the reported EchoNet numbers came from. It
calls `metric_main` in-process, hardcodes resolution 112, SHA-256s the metric sources
into the output for provenance, and can reuse verified reference statistics:

```bat
%PY% evaluate_echo_pools.py --real .\data\reference\dynamic_16 ^
     --fake .\data\generated\echo_16 --output .\results\echo_16
```

`--output` must not already exist. FID uses every frame (3125 × 16); FVD uses the first
2048 sorted clips, matching `fvd2048_16f`. `--reuse-real-stats <dir>` skips recomputing
the reference side.

**`../common/run_metrics.py`** — the generic driver, same engine via subprocess:

```bat
%PY% ..\common\run_metrics.py --real .\data\reference\dynamic_16 ^
     --fake .\data\generated\echo_16 --resolution 112 --metrics fvd2048_16f,fid50k_full
```

EchoNet is square at 112, so the `*_native` metric variants the private protocol needs
are **not** required here — the ordinary names work.

---

## Memorization / authenticity

Two steps: the first computes features and caches nearest neighbours, the second scores
against the whole TRAIN set.

Real clips follow `prep_reference_dataset.py` exactly (16 frames at 32 fps, channel-mean
grey, RGB replication, JPEG quality 100, 112×112). Reference-to-reference neighbours
**exclude the entire same clip**.

```bat
%PY% authenticity_echonet_repeated.py ^
     --root H:\EchoNet\EchoNet-Dynamic ^
     --generated .\data\generated\synthetic_full_ckpt10000 ^
     --out .\results\authenticity_repeated ^
     --repeats 50 --seed 0 --neighbors 32 --device cuda:0

%PY% authenticity_echonet_full.py ^
     --cache .\results\authenticity_repeated --out .\results\authenticity_full
```

`--check-only` and `--score-only` let the two halves run separately.
`authenticity_echonet_full.py` reuses the first script's validated frame features and
full-TRAIN neighbour caches, so with every TRAIN case in the reference the first cached
candidate is the exact nearest reference frame.

The rule is the same as the private side:
`fraction[d(query, r*) > min(distance(r*, other reference frames from different clips))]`.

**Feature spaces:** DINOv2 ViT-B/14 and StyleGAN-V's `inception-2015-12-05.pkl` — the
*exact* FID detector. The private analysis uses **torchvision Inception-v3** instead, so
the Inception columns are not comparable across datasets; DINOv2 is. See the note at the
end of `../common/README.md`.

---

## Status of this README

The FID/FVD chain above was reconstructed by tracing the scripts' defaults and the pool
paths they read and write (`data/reference/dynamic_16`, `data/generated/echo_16`,
`synthetic_full_ckpt10000`). Unlike `../Private dataset/README.md`, it carries **no
expected-output table**, because I have not re-run these stages to confirm they
reproduce the reported EchoNet figures. Treat the commands as the documented chain, not
as a verified reproduction, until one arm has been re-scored.
