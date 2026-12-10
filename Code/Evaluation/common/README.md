# Shared evaluation machinery

Both datasets score FID/FVD through the same vendored StyleGAN-V clone and share the
authenticity primitive. Set this up once — the per-dataset READMEs assume it.

| file | used by |
|---|---|
| `run_metrics.py` | FID/FVD driver, both datasets |
| `authenticity_test.py` | the Alaa et al. authenticity rule + `nn_min`; imported by the private chain |
| `stylegan-v-patches/` | local edits the reported metrics depend on |

## 1. Clone and patch StyleGAN-V

FID/FVD use HReynaud's fork, which is what EchoNet-Synthetic used.

```bat
set WORKDIR=C:\path\to\workdir
python run_metrics.py --setup-only
```

`--setup-only` clones the fork to `%WORKDIR%\external\stylegan-v`, adds the 112
`NUM_FRAMES_IN_BATCH` entries to the three metric modules (upstream raises
`KeyError: 112` without them), and checks dependencies. It does **not** apply the
patch — do that next:

```bat
cd %WORKDIR%\external\stylegan-v
git apply "C:\path\to\Code\Evaluation\common\stylegan-v-patches\01-native-metrics-and-nonsquare.patch"
```

`BASE_COMMIT.txt` records the fork commit the patch was generated against
(`f8331186c97b20b8cde679e46c98914975440056`).

### What the patch adds

Without it the **private-dataset native protocol cannot run**: its metric names are
not registered, so `calc_metrics_for_dataset.py` rejects them.

`src/metrics/metric_main.py` — six new registered metrics:

| metric | purpose |
|---|---|
| `fid50k_full_native` | **required by the private protocol.** `fid50k_full` with the image loader built at `resolution=None`, so non-square native frames (556×400) reach Inception, which resizes to 299 internally anyway |
| `fvd2048_16f_native` | **required by the private protocol.** The same change for the video loader |
| `fid1k` | cheap FID on 1000 samples; biased upward, valid only against sets scored at the same N |
| `fvd_quick` | FVD16 on `QUICK_N` videos |
| `fvd_quick_nf` | FVD on `QUICK_N` videos × `QUICK_F` frames — 16 frames is ~0.46 s here, about half a cycle, so `QUICK_F=32` covers the full 1.0 s the pipeline produces |
| `fid_quick` | FID on `QUICK_N`×16 frames |

`src/training/dataset.py` — `SGV_ALLOW_NONSQUARE=1` downgrades
`ImageFolderDataset`'s square-resolution guard to a notice. The `*_native` metrics
set `resolution=None` and bypass that guard already; this variable is only for
scoring non-square pools through the **ordinary** metric names. Neither driver sets
it, so it stays opt-in.

> `--resolution` is still required by every `*_native` metric, but it only selects
> the `NUM_FRAMES_IN_BATCH` batch size — it no longer constrains frame geometry.

## 2. `run_metrics.py`

Dataset-agnostic; resolves the clone through `WORKDIR`, so it runs from any
directory.

```bat
python run_metrics.py --real <dir> --fake <dir> --resolution <N> --metrics <names>
```

Both `--real` and `--fake` are directories of `<study>/0000.jpg` …

## 3. `authenticity_test.py`

Holds `nn_min` (chunked L2 nearest-neighbour with same-study and self exclusion) and
the Alaa et al. hypothesis test, with three columns:

* `A_xstudy` — `d_r` is the nearest real frame from a **different study**.
  **This is the column to report.**
* `A_paper` — `d_r` is the nearest other real **frame**, as literally defined. For
  video frames that neighbour is almost always the adjacent frame of the same clip,
  so `d_r` collapses and A ≈ 1 for everything.
* `A_code` — the official repo / synthcity line verbatim, kept for comparability
  with papers that used that code. Also ≈ 1 for everything.

The private chain imports `nn_min` from here, so put this directory on the path:

```bat
set PYTHONPATH=C:\path\to\Code\Evaluation\common
```

## Environment

Dependencies are listed in [`../../README.md`](../../README.md#requirements).
Generation needs `diffusers 0.32.2`; the metric and authenticity scripts need only
torch, numpy, scipy and OpenCV, and run under either torch 2.4.1 or 2.5.1.

Set `PYTHONIOENCODING=utf-8` — one dependency prints a non-ASCII character.

## Known inconsistency between the datasets

The two memorization analyses use **different Inception networks**:

* private (`authenticity_test.py`) — `torchvision.models.inception_v3`,
  `IMAGENET1K_V1`, fed at 299
* EchoNet (`../EchoNetDynamic/authenticity_echonet_repeated.py`) — StyleGAN-V's
  `inception-2015-12-05.pkl`, the exact FID detector, 2048-d pool features, internal
  resize

Different weights and different preprocessing, so **authenticity values in Inception
space are not comparable across the two datasets**. DINOv2 ViT-B/14 is the same
model in both. Report the DINOv2 column across datasets, or re-run one side before
putting Inception numbers side by side.
