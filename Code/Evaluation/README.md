# Evaluation

```
common/                      shared by both datasets
    run_metrics.py           generic FID/FVD driver
    authenticity_test.py     Alaa et al. rule + nn_min
    stylegan-v-patches/      local edits the released metrics depend on
    README.md                SETUP — read this first

Private dataset/             FID/FVD stages 1-3 + authenticity ladder
EchoNetDynamic/              FID/FVD stages 1-3 + authenticity (repeated -> full)
```

**FID/FVD is one engine.** Both datasets score through the same vendored StyleGAN-V
clone (HReynaud's fork, as EchoNet-Synthetic used). `common/run_metrics.py` is
dataset-agnostic and drives both. `EchoNetDynamic/evaluate_echo_pools.py` is kept
because it produced the reported EchoNet numbers — it adds provenance hashing and
reference-stat reuse, but calls the same metrics.

**Memorization is one method, two drivers.** Same hypothesis test, same two feature
spaces; what differs is the data reader, the neighbour-exclusion granularity
(same-study vs same-clip), the repeat count (10 vs 50) and the reference design
(4-rung ladder vs full TRAIN). The private chain imports `nn_min` from
`common/authenticity_test.py`; the EchoNet chain reimplements that step inline.

## Two things to know before reporting numbers

1. **The patch in `common/stylegan-v-patches/` is not optional.** `run_metrics.py
   --setup-only` clones the fork and adds the 112 batch-size entries, but the
   `fid50k_full_native` / `fvd2048_16f_native` metrics the **private** protocol
   requests are a separate local edit. Without it, stage 3 of the private pipeline
   fails with an unregistered-metric error. EchoNet is square at 112 and does not
   need them.

2. **The two memorization analyses use different Inception networks** — torchvision
   `inception_v3` (private) versus StyleGAN-V's `inception-2015-12-05.pkl` (EchoNet).
   Authenticity values in Inception space are therefore **not comparable across the
   two datasets**. DINOv2 ViT-B/14 is identical in both. Report DINOv2 across
   datasets, or re-run one side first.

## Reproduction status

| | FID/FVD | memorization |
|---|---|---|
| private | expected-output table in its README, verified | commands traced, not re-run |
| EchoNet | commands traced, **no** expected-output table | commands traced, not re-run |

Only the private FID/FVD pipeline currently ships with numbers to check a rerun
against. Each README says which of its sections are verified.
