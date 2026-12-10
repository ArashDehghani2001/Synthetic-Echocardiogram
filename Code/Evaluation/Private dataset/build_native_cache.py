"""Generate ONCE, keep the raw native frames, post-process later for free.

Every post-processing experiment so far has regenerated the pool, because the builders
applied their operator at native resolution and then kept only the 256x256 JPEGs. That
throws away the one expensive artefact: the raw 556x400 generator output. A new gamma, a
new kernel, a new histogram target then costs 8 GPU-hours instead of a few CPU-minutes.

This writes the raw native frames and nothing else:

    <out>/native/synthetic_XXXX/0000.png ...   556x400 greyscale, UNMASKED, lossless

Unmasked is deliberate: the operators are applied to the unmasked frame and the sector mask
is applied afterwards, so caching pre-mask keeps that order reproducible.

Operators are then applied by apply_operator_pool.py, which reads this cache and writes a
scored-ready 256x256 pool without touching a GPU.

    python build_native_cache.py --i0 0   --n 500 --device cuda:0
    python build_native_cache.py --i0 500 --n 500 --device cuda:1
"""
# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\build_native_cache.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
import argparse
import os
import sys
import time
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

warnings.filterwarnings("ignore")
import torch
from PIL import Image

HERE = os.environ.get("WORKDIR", r"C:\Users\Arash\HumanEvaluation")
ROOT = os.environ.get("PROJECT_ROOT", r"C:\Users\Arash")
# Weights may live apart from the datasets; CKPT_ROOT overrides ROOT for checkpoints.
CKPT_ROOT = os.environ.get("CKPT_ROOT", ROOT)
sys.path.insert(0, HERE)
from diffusers import (AutoencoderKLTemporalDecoder, StableVideoDiffusionPipeline,
                       UNetSpatioTemporalConditionModel)
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

SCALING = 0.18215
OUT_W, OUT_H = 556, 400


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(
        HERE, "data", "generated", "_allviews_best_1k"))
    ap.add_argument("--svd-unet", default=os.path.join(
        CKPT_ROOT, "SVD", "outputs", "lpips", "checkpoint-39500"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--i0", type=int, default=0)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--export-frames", type=int, default=25,
                    help="KEEP ALL GENERATED FRAMES. 16 is enough for the "
                         "consecutive protocol but the 32 fps pattern needs "
                         "index 23, so truncating forces a full regeneration.")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--noise-aug", type=float, default=0.02)
    ap.add_argument("--motion", type=int, default=127)
    ap.add_argument("--fps-cond", type=int, default=7)
    ap.add_argument("--seed0", type=int, default=60000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    nat_root = os.path.join(args.out, "native")
    os.makedirs(nat_root, exist_ok=True)
    dev = args.device

    from ImageModel import LatentImageModel
    ldm = LatentImageModel(model_link=os.path.join(
        CKPT_ROOT, "ddpm-512Epoch149", "unet", "diffusion_pytorch_model.safetensors"),
        device=dev)
    ldm.vae.config.scaling_factor = SCALING

    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        os.path.join(ROOT, "SVD", "outputs"), subfolder="vae", torch_dtype=torch.float16)
    sd = torch.load(os.path.join(CKPT_ROOT, "lpips_AE.pth"), map_location="cpu",
                    weights_only=False)
    vae.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()},
                        strict=True)
    vae.config.scaling_factor = SCALING
    vae = vae.eval().to(dev)
    del sd
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        args.svd_unet, subfolder="unet", torch_dtype=torch.float16,
        low_cpu_mem_usage=False, use_safetensors=True)
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid-xt",
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(
            os.path.join(CKPT_ROOT, "SVD", "outputs", "simo_spatial_scaled"),
            subfolder="image_encoder", torch_dtype=torch.float16),
        feature_extractor=CLIPImageProcessor.from_pretrained(
            os.path.join(CKPT_ROOT, "SVD", "outputs", "simo_spatial_scaled"),
            subfolder="feature_extractor", variant="fp16", torch_dtype=torch.float16),
        vae=vae, unet=unet, torch_dtype=torch.float16, variant="fp16").to(dev)
    pipe.set_progress_bar_config(disable=True)

    print("ckpt %s | scaling %.5f | noise_aug %.3f | %d->%d frames | native cache -> %s\n"
          % (os.path.basename(args.svd_unet), SCALING, args.noise_aug, args.frames,
             args.export_frames, nat_root), flush=True)

    t0, made = time.time(), 0
    for i in range(args.i0, args.i0 + args.n):
        name = "synthetic_%04d" % i
        dst = os.path.join(nat_root, name)
        if os.path.isdir(dst) and len(os.listdir(dst)) == args.export_frames:
            continue
        torch.manual_seed(args.seed0 + i)
        cond = ldm.generate(H=512, W=512, num_inference_steps=args.steps, batch_size=1)[0]
        g = torch.Generator(device=dev).manual_seed(args.seed0 + i)
        with torch.no_grad(), torch.autocast("cuda", enabled=True):
            fr = pipe(cond.convert("RGB"), height=512, width=512,
                      num_frames=args.frames, decode_chunk_size=1,
                      motion_bucket_id=args.motion, fps=args.fps_cond,
                      noise_aug_strength=args.noise_aug,
                      num_inference_steps=args.steps, generator=g).frames[0]
        os.makedirs(dst, exist_ok=True)
        for j, f in enumerate(fr[:args.export_frames]):
            f.convert("L").resize((OUT_W, OUT_H), Image.Resampling.BICUBIC).save(
                os.path.join(dst, "%04d.png" % j), "PNG", optimize=False)
        made += 1
        if made % 10 == 0:
            el = time.time() - t0
            left = args.i0 + args.n - i - 1
            print("  %d/%d  %.1f s/clip  eta %.2f h"
                  % (i + 1 - args.i0, args.n, el / made, left * el / made / 3600),
                  flush=True)
    print("\ndone: %d new clips in %.2f h" % (made, (time.time() - t0) / 3600), flush=True)


if __name__ == "__main__":
    main()
