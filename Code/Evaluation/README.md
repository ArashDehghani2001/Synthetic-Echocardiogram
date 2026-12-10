# Evaluation

```
common/                      shared by both datasets — set this up first
    run_metrics.py           FID/FVD driver
    authenticity_test.py     Alaa et al. authenticity rule + nn_min
    stylegan-v-patches/      local edits the reported metrics depend on

Private dataset/             FID/FVD stages 1-3 + authenticity ladder
EchoNetDynamic/              FID/FVD stages 1-3 + authenticity
```

**FID/FVD is one engine.** Both datasets score through the same vendored StyleGAN-V
clone (HReynaud's fork, as EchoNet-Synthetic used), driven by the dataset-agnostic
`common/run_metrics.py`. `EchoNetDynamic/evaluate_echo_pools.py` is the script the
reported EchoNet numbers came from — it adds provenance hashing and reference-stat
reuse, but calls the same metrics.

**Memorization is one method with two drivers.** Same hypothesis test, same two
feature spaces. What differs is the data reader, the neighbour-exclusion granularity
(same-study vs same-clip), the repeat count (10 vs 50) and the reference design
(4-rung ladder vs full TRAIN). The private chain imports `nn_min` from
`common/authenticity_test.py`; the EchoNet chain reimplements that step inline.

## Two things to know before reporting numbers

1. **The patch in `common/stylegan-v-patches/` is not optional.**
   `run_metrics.py --setup-only` clones the fork and adds the 112 batch-size
   entries, but the `fid50k_full_native` / `fvd2048_16f_native` metrics the
   **private** protocol requests are a separate local edit. Without it, stage 3 of
   the private pipeline fails with an unregistered-metric error. EchoNet is square
   at 112 and does not need them.

2. **The two memorization analyses use different Inception networks** — torchvision
   `inception_v3` (private) versus StyleGAN-V's `inception-2015-12-05.pkl`
   (EchoNet). Authenticity values in Inception space are therefore **not comparable
   across the two datasets**. DINOv2 ViT-B/14 is identical in both, so report the
   DINOv2 column across datasets, or re-run one side first.

## Reported values

These READMEs give the commands and the protocol only. The FID, FVD and
authenticity values the pipeline produces are reported in the paper; nothing here
restates them, so a rerun is compared against the paper rather than against this
documentation.

The private FID/FVD chain has been run end to end as written. The EchoNet chain is
documented from the scripts' defaults and the pool paths they read and write, and
has not been re-run in that form.
