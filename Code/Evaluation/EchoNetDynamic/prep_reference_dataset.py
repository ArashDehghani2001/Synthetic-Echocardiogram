"""Build the real reference set in EchoNet-Synthetic / StyleGAN-V format.

Mirrors `scripts/create_reference_dataset.py` from HReynaud/EchoNet-Synthetic so the real
and generated sets go through identical preprocessing:

    decode at 112x112  ->  resample to 32 fps, take first N frames
                       ->  greyscale by CHANNEL MEAN, replicated to 3 channels
                       ->  <out>/<video_name>/0000.jpg ...  (quality=100, uint8)

EchoNet-Dynamic is already 112x112, so no spatial resampling happens here at all -- which is
exactly the asymmetry to be aware of when comparing against generated clips that come down
from 256.

    python prep_reference_dataset.py --frames 16 --output ./data/reference/dynamic_16
    python prep_reference_dataset.py --frames 16 --roundtrip \
        --output ./data/reference/dynamic_16_roundtrip

The --roundtrip form pushes each real clip through 112 -> 256 -> lsinv -> 112, i.e. the same
resampling path a generated clip takes. Scoring that against the plain reference gives the
*preprocessing floor*: the FVD/FID a perfect generator would score through your pipeline.
Report your numbers against that floor, not against zero.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd

cv2.setNumThreads(0)

# Their target_count table, keyed by frame count.
TARGET_COUNT = {16: 3125, 128: 2048}


def resample_take(n_src, src_fps, dst_fps, n_out):
    """Verbatim port of create_reference_dataset.py (lines 52-62):

        duration        = nframes / fps
        if duration < frames / target_fps: skip
        new_frame_count = np.floor(target_fps / fps * nframes)
        indices         = np.linspace(0, nframes, new_frame_count, endpoint=False).round()
        assert len(indices) >= frames
        indices         = indices[:frames]

    `np.floor`, not `round` -- the two disagree for 49% of EchoNet videos and shift 2 of the
    16 sampled frames by one source frame in 47.5% of them.
    """
    if n_src / src_fps < n_out / dst_fps:          # their threshold_duration check
        return None
    new_frame_count = int(np.floor(dst_fps / src_fps * n_src))
    idx = np.linspace(0, n_src, new_frame_count, endpoint=False).round().astype(int)
    if len(idx) < n_out:                           # their assert
        return None
    return idx[:n_out]


def save_as_img(video_uint8, folder, ext):
    """Byte-compatible with echosyn.common.save_as_img."""
    os.makedirs(folder, exist_ok=True)
    for i in range(video_uint8.shape[0]):
        imageio.imwrite(os.path.join(folder, f"{i:04d}.{ext}"), video_uint8[i], quality=100)


def is_complete(folder, n, ext):
    return os.path.isdir(folder) and len(
        [f for f in os.listdir(folder) if f.endswith("." + ext)]) >= n


def build_roundtrip(size, big, lam, interp):
    """Damped inverse of the 112 -> big upsample used at SVD training time."""
    A = cv2.resize(np.eye(size, dtype=np.float32), (size, big),
                   interpolation=interp).astype(np.float64)
    M = np.linalg.solve(A.T @ A + lam * np.eye(size), A.T)

    def fn(gray):                       # (size, size) float -> (size, size) float
        up = cv2.resize(gray, (big, big), interpolation=interp)
        return np.clip(M @ up @ M.T, 0, 255)

    return fn


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=r"H:\EchoNet\EchoNet-Dynamic")
    p.add_argument("--output", default="./data/reference/dynamic_16")
    p.add_argument("--frames", type=int, default=16, help="frames per clip (16 or 128)")
    p.add_argument("--fps", type=int, default=32, help="their --fps default")
    p.add_argument("--size", type=int, default=112, help="EchoNet is already 112")
    p.add_argument("--count", type=int, default=None,
                   help="videos to keep; defaults to their table {16: 3125, 128: 2048}")
    p.add_argument("--split", default="ALL", choices=["ALL", "TRAIN", "VAL", "TEST"],
                   help="ALL matches their counts (3125 > the 1277 in TEST alone)")
    p.add_argument("--ext", default="jpg")
    p.add_argument("--roundtrip", action="store_true",
                   help="also apply 112 -> big -> lsinv -> 112, to measure the preprocessing floor")
    p.add_argument("--big", type=int, default=256, help="generation resolution, for --roundtrip")
    p.add_argument("--lam", type=float, default=1e-2, help="Tikhonov damping, for --roundtrip")
    args = p.parse_args(argv)

    target = args.count or TARGET_COUNT.get(args.frames)
    if target is None:
        raise SystemExit(f"No default count for --frames {args.frames}; pass --count.")
    os.makedirs(args.output, exist_ok=True)

    fl = pd.read_csv(os.path.join(args.root, "FileList.csv"))
    if args.split != "ALL":
        fl = fl[fl.Split == args.split]
    rows = list(fl.itertuples())

    rt = build_roundtrip(args.size, args.big, args.lam, cv2.INTER_CUBIC) if args.roundtrip else None
    print(f"root      : {args.root}")
    print(f"split     : {args.split}  ({len(rows)} videos available)")
    print(f"target    : {target} clips of {args.frames} frames @ {args.fps} fps, "
          f"{args.size}x{args.size}")
    print(f"roundtrip : {'112 -> %d -> lsinv -> 112 (lam=%g)' % (args.big, args.lam) if rt else 'no'}")
    print(f"output    : {os.path.abspath(args.output)}\n")

    manifest = os.path.join(args.output, "manifest.csv")
    if not os.path.exists(manifest):
        with open(manifest, "w", newline="") as f:
            csv.writer(f).writerow(["FileName", "Split", "SrcFrames", "SrcFPS", "OutFrames"])

    kept, skipped_short, skipped_read, t0 = 0, 0, 0, time.time()
    for r in rows:
        if kept >= target:
            break
        stem = str(r.FileName)[:-4] if str(r.FileName).endswith(".avi") else str(r.FileName)
        folder = os.path.join(args.output, stem)
        if is_complete(folder, args.frames, args.ext):
            kept += 1
            continue

        # Their script indexes off FileList.csv's NumberOfFrames/FPS, not the decoded count.
        # Verified identical on a 40-video sample, but match the source of truth they use.
        src_fps = float(getattr(r, "FPS", 0) or 50.0)
        n_src = int(getattr(r, "NumberOfFrames", 0) or 0)
        idx = resample_take(n_src, src_fps, args.fps, args.frames)
        if idx is None:                       # their threshold_duration check / assert
            skipped_short += 1
            continue

        # Indices come from the CSV, so only decode as far as the last one we need --
        # about 25 of ~171 frames for the 16-frame protocol.
        need = int(idx.max()) + 1
        path = os.path.join(args.root, "Videos", stem + ".avi")
        cap = cv2.VideoCapture(path)
        frames = []
        try:
            if not cap.isOpened():
                skipped_read += 1
                continue
            while len(frames) < need:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
        finally:
            cap.release()
        if not frames:
            skipped_read += 1
            continue
        idx = np.clip(idx, 0, len(frames) - 1)   # safety if the CSV count overshoots

        # Greyscale by channel mean, exactly as their script does.
        clip = np.stack([frames[i][:, :, :3].astype(np.float64).mean(axis=-1) for i in idx])
        if clip.shape[1] != args.size or clip.shape[2] != args.size:
            clip = np.stack([cv2.resize(c, (args.size, args.size),
                                        interpolation=cv2.INTER_AREA) for c in clip])
        if rt is not None:
            clip = np.stack([rt(c) for c in clip])
        clip = clip.clip(0, 255).astype(np.uint8)
        save_as_img(np.repeat(clip[..., None], 3, axis=-1), folder, args.ext)

        with open(manifest, "a", newline="") as f:
            csv.writer(f).writerow([stem, getattr(r, "Split", ""), len(frames),
                                    src_fps, args.frames])
        kept += 1
        if kept % 250 == 0:
            el = time.time() - t0
            print(f"  {kept}/{target}  {el:6.1f}s  eta {el / kept * (target - kept):6.1f}s",
                  flush=True)

    folders = sorted(d for d in os.listdir(args.output)
                     if os.path.isdir(os.path.join(args.output, d)) and not d.startswith("_"))
    bad = [d for d in folders if not is_complete(os.path.join(args.output, d), args.frames, args.ext)]
    probe = np.asarray(imageio.imread(
        os.path.join(args.output, folders[0], f"0000.{args.ext}")))
    print(f"\nkept {kept}  (too short: {skipped_short}, unreadable: {skipped_read})")
    print(f"folders written : {len(folders)}   incomplete: {len(bad)}")
    print(f"frame           : {probe.shape} {probe.dtype}  "
          f"channels equal: {np.array_equal(probe[..., 0], probe[..., 2])}")
    if kept < target:
        print(f"\nWARNING: only {kept} of {target} clips -- widen --split or lower --count.")

    print("\nNext:\n"
          "  python src/scripts/calc_metrics_for_dataset.py \\\n"
          f"    --real_data_path {args.output} \\\n"
          "    --fake_data_path ./data/generated/echo_16 \\\n"
          f"    --mirror 0 --gpus 1 --resolution {args.size} \\\n"
          "    --metrics fvd2048_16f,fid50k_full --verbose 0 --use_cache 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
