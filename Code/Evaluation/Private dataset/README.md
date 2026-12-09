# Private dataset — evaluation

Two analyses:

* **FID/FVD** (stages 1–3 below) — generate a 1000-clip pool, build the 32 fps pools
  at native 556×400, and score them.
* **Memorization / authenticity** (last section) — the Alaa et al. test on the
  TRAIN+VAL pool.

Read `../common/README.md` first: it sets up the patched StyleGAN-V clone that the
FID/FVD stages require, and it holds `run_metrics.py` and `authenticity_test.py`.

These files are copies of the originals in `C:\Users\Arash\HumanEvaluation`. The only
change is that their data roots are absolute, so they run from any directory:

| variable | default | holds |
|---|---|---|
| `WORKDIR` | `C:\Users\Arash\HumanEvaluation` | `data/`, `external/stylegan-v` |
| `PROJECT_ROOT` | `C:\Users\Arash` | checkpoints, `All_views*` |

Interpreter: `C:\Users\klabv\.conda\envs\arash\python.exe`
Set `PYTHONIOENCODING=utf-8` (one dependency prints a non-ASCII character).

---

## The configuration these commands reproduce

| | |
|---|---|
| image model (LIDM) | `ddpm-512Epoch149` |
| video model (LVDM) | **SVD `checkpoint-39500`** |
| autoencoder | `lpips_AE.pth`, **scaling 0.18215** |
| CLIP encoder | `SVD/outputs/simo_spatial_scaled` |
| sampling | 25 frames, 50 steps, motion 127, fps 7, **noise_aug 0.02**, decode_chunk 1 |
| geometry | 512x512 -> 556x400 bicubic -> operator -> sector mask |
| operator | `K = delta + 0.30 * M` (5x5), applied at **native**, before the mask |
| temporal | 32 fps: source indices 0,2,3,5,6,8,9,11,12,14,16,17,19,20,22,23 (0.46 s) |

Checkpoint-39500 is the final private-dataset pipeline. Other checkpoints are not used.

---

## Stage 1 — generate the 1000-clip native cache (GPU, ~8.5 h on two GPUs)

Generates once and keeps **all 25 frames**. Truncating to 16 would make the 32 fps
protocol impossible, since it needs source index 23.

```bat
set PYTHONIOENCODING=utf-8
set PY=C:\Users\klabv\.conda\envs\arash\python.exe

%PY% build_native_cache.py --out %WORKDIR%\data\generated\_allviews_best25_1k ^
    --i0 0   --n 500 --device cuda:0
%PY% build_native_cache.py --out %WORKDIR%\data\generated\_allviews_best25_1k ^
    --i0 500 --n 500 --device cuda:1
```

Resumable: a clip whose 25 frames already exist is skipped. Output is raw, **unmasked**
556x400 PNG — the operator is applied later, so the cache supports any operator without
regenerating. Throughput ~61 s/clip per GPU.

Defaults already match the table above (`--seed0 60000`); pass nothing else.

## Stage 2 — build the 32 fps pools at native resolution (CPU, ~12 min)

Writes the synthetic arms (raw and gamma=0.30) and the real all-40 reference, all at
556x400 with no downsample. Real windows are resampled **per cine from its own
`cine_rate`** — 785 cines are 50 fps but 8 are 47/52/53/62/64.

```bat
%PY% build_32fps_native_res.py --n 1000 --ops none gamma:0.30
```

Produces:

```
data\generated\_allviews_best25_32fps_nativeres\g000       1000 clips x 16 frames
data\generated\_allviews_best25_32fps_nativeres\gamma030   1000 clips x 16 frames
data\generated\_allviews_all40_32fps_nativeres\real_A      1000 clips x 16 frames
data\generated\_allviews_all40_32fps_nativeres\real_B      1000 clips x 16 frames   (floor)
```

## Stage 3 — score (GPU, ~8 min per arm)

`*_native` metrics set `resolution=None`, which skips the square-resolution check so
frames reach the detectors at 556x400. `--resolution 256` is still required but only
selects the batch size.

```bat
set M=fvd2048_16f_native,fid50k_full_native
set R=%WORKDIR%\data\generated\_allviews_all40_32fps_nativeres
set F=%WORKDIR%\data\generated\_allviews_best25_32fps_nativeres

set RM=..\common\run_metrics.py

%PY% %RM% --real %R%\real_A --fake %F%\g000     --resolution 256 --metrics %M%
%PY% %RM% --real %R%\real_A --fake %F%\gamma030 --resolution 256 --metrics %M%
%PY% %RM% --real %R%\real_A --fake %R%\real_B   --resolution 256 --metrics %M%
```

### Expected output (1000 clips per arm, all 40 patients)

| arm | FVD | FID |
|---|---|---|
| raw (gamma = 0) | 124.20 | 27.11 |
| **gamma = 0.30** | **84.71** | **25.54** |
| floor (real_A vs real_B) | 17.08 | 3.43 |

Generation is stochastic but seeded (`--seed0 60000`, `torch.manual_seed`), so a rerun on
the same GPU type should reproduce these closely. FID has ~1e-5 run-to-run variation from
non-deterministic GPU reduction order; FVD reproduces to ~16 significant figures.

---

## Optional

**256x256 variant** (what the rest of the project reports, and the EchoNet-Synthetic
convention):

```bat
%PY% build_32fps_from_cache.py --ops none gamma:0.30
%PY% build_32fps_references.py --n 1000
%PY% ..\common\run_metrics.py --real %WORKDIR%\data\generated\_allviews_all40_32fps\real_A ^
     --fake %WORKDIR%\data\generated\_allviews_best25_32fps\gamma030 --resolution 256
```
Gives 89.57 / 23.24 for gamma=0.30. The native and 256 protocols differ by <5 % on FVD
and <4 points on FID, with the floor unchanged — so the downsample is not load-bearing.

**Verify a pool before reporting it:**

```bat
%PY% audit_pools.py
```
Checks provenance (no real frame can enter the generator), leakage (no shared frame hashes
with the reference), that each pool re-derives from the cache under its stated operator,
structure, and that no clip is degenerate.

---

## Notes

* **FID/FVD consume the clips that exist**, not 50 000 / 2048. With 1000 clips x 16 frames
  that is 16 000 frames for FID and 1000 clips for FVD. State the sample size in captions.
* **Both arms must share one temporal protocol.** Scoring a consecutive synthetic pool
  against a 32 fps real arm roughly doubles FVD and is meaningless; the two arms here are
  resampled by the same rule.
* `../common/run_metrics.py` needs the patched StyleGAN-V clone at
  `%WORKDIR%\external\stylegan-v`. `--setup-only` clones it and applies the 112 batch
  entries, but the `*_native` metrics these commands request come from
  `../common/stylegan-v-patches/` and must be applied separately — see
  `../common/README.md`. Without that patch stage 3 fails with an unregistered-metric
  error.

---

## Memorization / authenticity

`authenticity_ladder_paper.py` — the manuscript version. It supersedes
`authenticity_ladder.py` and `authenticity_clip_analysis.py` Part A, fixing two defects
in those: shared random draws across feature spaces (the generator is now reseeded per
space, so all spaces see the same splits, window starts and clip picks, making encoder
comparisons paired), and unpaired rung tests (per-repeat values are retained and
contrasts are tested with `scipy.ttest_rel`, 9 df).

Design: reference = 193 cines, one 16-frame 32 fps window each, redrawn per repeat;
pool = TRAIN+VAL, 232 cines — everything the model was exposed to.

It imports `draw`/`split`/`windows` from `authenticity_clipmatched.py` (this folder) and
`nn_min` from `authenticity_test.py` (`../common/`), so **`../common` must be on the
path**:

```bat
set PYTHONIOENCODING=utf-8
set PYTHONPATH=C:\Users\Arash\Code\Evaluation\common
set PY=C:\Users\klabv\.conda\envs\arash\python.exe

%PY% authenticity_ladder_paper.py --pool trainval --repeats 10 --device cuda:0 ^
     --out authenticity_ladder_paper
```

`--n-ref` defaults to the full reference and `--n-query` to the TEST count; `--seed 0`
is the reported run.

**Report the `A_xstudy` column**, not `A_paper` or `A_code` — both of those collapse to
≈1 for video frames because the nearest other real frame is the adjacent frame of the
same clip. `../common/README.md` explains all three.

**Feature spaces:** DINOv2 ViT-B/14 and torchvision Inception-v3. The EchoNet analysis
uses a *different* Inception (StyleGAN-V's FID detector), so the Inception columns are
not comparable across datasets — see the note at the end of `../common/README.md`.

Both `authenticity_ladder_paper.py` and `authenticity_clipmatched.py` read
`All_views`, `All_views_patient_map.csv` and `All_views_full_masked/manifest.csv`
under `PROJECT_ROOT`.
