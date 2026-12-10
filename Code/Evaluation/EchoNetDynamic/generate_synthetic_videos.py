"""Fully synthetic echo videos: latent DDPM makes the first frame, SVD animates it.

This is EchoNet-Synthetic's "LIDM Generated Hearts" setting (their Table 2, Dyn:
FID 28.8, FVD16 103.5). No real data is used at generation time.

    DDPM (4x32x32 latent, 250 steps, clip_sample=False, trailing)
      -> decode with the VAE -> 256x256 first frame  (= 112 padded to 128, nearest x2)
      -> SVD (50 steps, sigma_max 100, fps 7, motion 127, noise_aug 0.02, decode_chunk 1)
      -> 50 frames at 256
      -> resample to 16 frames @ 32 fps (np.floor rule, as the reference set)
      -> grey (channel mean), block-average x2, crop 8px -> 112
      -> <out>/<name>/0000.jpg .. 0015.jpg

Both stages use the best configuration measured on this data:
    image model : FID 5.98 on 50k frames (VAE floor 5.10)
    video model : FVD 101.5 / FID 17.2 at N=256 with real-frame conditioning
                  (sigma_max 700 -> 291.0, so the sigma_max override matters a lot)

    python generate_synthetic_videos.py --device cuda:0 --shard 0/2
    python generate_synthetic_videos.py --device cuda:1 --shard 1/2
    python run_metrics.py --real ./data/reference/dynamic_16 --fake <out> \
        --metrics fvd2048_16f,fid50k_full
"""
import argparse
import csv
import os
import time
import warnings

import numpy as np
import torch
from PIL import Image
import imageio.v2 as imageio

warnings.filterwarnings("ignore")
from diffusers import (AutoencoderKLTemporalDecoder, DDPMScheduler, EulerDiscreteScheduler,
                       StableVideoDiffusionPipeline, UNet2DModel,
                       UNetSpatioTemporalConditionModel)
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

NATIVE, PAD, F = 112, 8, 2
BASE = "stabilityai/stable-video-diffusion-img2vid-xt"
# Checkpoint root: set CKPT_ROOT (or PROJECT_ROOT) to relocate the weights.
CKPT_ROOT = os.environ.get("CKPT_ROOT", os.environ.get("PROJECT_ROOT", "C:/Users/Arash"))


def to_native(a256):
    """[N,256,256] -> [N,112,112]: block-average xF then crop the pad. Exact inverse."""
    n, h, w = a256.shape
    a = a256.reshape(n, h // F, F, w // F, F).mean(axis=(2, 4))
    return a[:, PAD:PAD + NATIVE, PAD:PAD + NATIVE]


def resample_take(frames, src_fps, dst_fps, n_out):
    n = len(frames)
    idx = np.linspace(0, n, int(np.floor(dst_fps / src_fps * n)), endpoint=False).round().astype(int)
    if len(idx) < n_out:
        raise ValueError("{} frames -> {}, need {}".format(n, len(idx), n_out))
    return [frames[i] for i in np.clip(idx, 0, n - 1)[:n_out]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ddpm-unet", default=os.path.join(CKPT_ROOT, "ddpm-256pad", "unet"))
    ap.add_argument("--svd-unet", default=os.path.join(
        CKPT_ROOT, "viewResult", "echonet_gan", "checkpoint-10000"))
    ap.add_argument("--vae", default=os.path.join(
        CKPT_ROOT, "VAE", "vae_gan_224", "checkpoints", "vae_epoch_60.pth"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=3125)
    ap.add_argument("--image-steps", type=int, default=250)
    ap.add_argument("--video-steps", type=int, default=50)
    ap.add_argument("--sigma-max", type=float, default=100.0)
    ap.add_argument("--num-frames", type=int, default=50)
    ap.add_argument("--src-fps", type=float, default=50.0)
    ap.add_argument("--dst-fps", type=float, default=32.0)
    ap.add_argument("--exp-frames", type=int, default=16)
    ap.add_argument("--fps-cond", type=int, default=7)
    ap.add_argument("--motion", type=int, default=127)
    ap.add_argument("--ef-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="draw a commanded EF uniformly in [LO,HI] per clip and put it in "
                         "the motion slot as EF*--ef-scale. Omit for the unconditional "
                         "constant --motion. EF is drawn from an RNG seeded by that clip's "
                         "own seed, so sharding cannot change which EF a clip gets and the "
                         "run is reproducible.")
    ap.add_argument("--ef-scale", type=float, default=3.0)
    ap.add_argument("--noise-aug", type=float, default=0.02)
    ap.add_argument("--decode-chunk", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=70000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out or os.path.join(here, "data", "generated", "synthetic_full_ckpt10000")
    os.makedirs(out, exist_ok=True)
    si, sn = (int(x) for x in args.shard.split("/"))
    dev, dt = args.device, torch.float16

    vae = AutoencoderKLTemporalDecoder.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=dt)
    sd = torch.load(args.vae, map_location="cpu")
    vae.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()}, strict=True)
    vae = vae.to(dev).eval()
    SF = vae.config.scaling_factor
    del sd
    ddpm = UNet2DModel.from_pretrained(args.ddpm_unet).to(dev).eval()
    dsched = DDPMScheduler(num_train_timesteps=1000, prediction_type="v_prediction",
                           clip_sample=False, timestep_spacing="trailing")
    svd = UNetSpatioTemporalConditionModel.from_pretrained(args.svd_unet, subfolder="unet", torch_dtype=dt)
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        BASE, unet=svd, vae=vae, torch_dtype=dt, variant="fp16",
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(BASE, subfolder="image_encoder", variant="fp16", torch_dtype=dt),
        feature_extractor=CLIPImageProcessor.from_pretrained(BASE, subfolder="feature_extractor"),
    ).to(dev)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, sigma_max=args.sigma_max)
    size = (NATIVE + 2 * PAD) * F

    names = ["synth_{:05d}".format(i) for i in range(args.n)]
    mine = [i for i in range(args.n) if i % sn == si]
    todo = [i for i in mine
            if not (os.path.isdir(os.path.join(out, names[i])) and
                    len([f for f in os.listdir(os.path.join(out, names[i])) if f.endswith(".jpg")]) >= args.exp_frames)]
    print("ddpm : {}\nsvd  : {}\nvae  : {}".format(args.ddpm_unet, args.svd_unet, args.vae))
    print("image {} steps | video {} steps, sigma_max {} | out {}".format(
        args.image_steps, args.video_steps, args.sigma_max, out))
    print("shard {}/{}: {} videos, {} to generate".format(si, sn, len(mine), len(todo)), flush=True)
    if not todo:
        return

    manifest = os.path.join(out, "manifest_shard{}of{}.csv".format(si, sn))
    new = not os.path.exists(manifest)
    mf = open(manifest, "a", newline="")
    mw = csv.writer(mf)
    if new:
        mw.writerow(["name", "seed", "ddpm_unet", "svd_unet", "vae", "image_steps",
                     "video_steps", "sigma_max", "fps_cond", "motion", "noise_aug", "ef"])

    @torch.no_grad()
    def first_frame(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        z = torch.randn(1, 4, 32, 32, device=dev, generator=g)
        dsched.set_timesteps(args.image_steps, device=dev)
        for t in dsched.timesteps:
            z = dsched.step(ddpm(z, t).sample, t, z).prev_sample
        r = vae.decode((z / SF).half(), num_frames=1).sample.clamp(-1, 1)
        a = ((r.float().cpu().numpy()[0].mean(0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(np.repeat(a[..., None], 3, -1))

    t0 = time.time()
    for k, i in enumerate(todo):
        seed = args.seed0 + i
        if args.ef_range:
            ef = float(np.random.default_rng(seed).uniform(*args.ef_range))
            bucket = int(round(ef * args.ef_scale))
        else:
            ef, bucket = float("nan"), args.motion
        cond = first_frame(seed)
        g = torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad():
            clip = pipe(cond, height=size, width=size, num_frames=args.num_frames,
                        num_inference_steps=args.video_steps, fps=args.fps_cond + 1,
                        motion_bucket_id=bucket, noise_aug_strength=args.noise_aug,
                        decode_chunk_size=args.decode_chunk, generator=g).frames[0]
        sub = resample_take(clip, args.src_fps, args.dst_fps, args.exp_frames)
        small = to_native(np.stack([np.asarray(f.convert("RGB"), dtype=np.float64).mean(-1) for f in sub]))
        d = os.path.join(out, names[i])
        os.makedirs(d, exist_ok=True)
        for j, a in enumerate(small):
            imageio.imwrite(os.path.join(d, "{:04d}.jpg".format(j)),
                            np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, -1), quality=100)
        mw.writerow([names[i], seed, args.ddpm_unet, args.svd_unet, args.vae, args.image_steps,
                     args.video_steps, args.sigma_max, args.fps_cond, bucket, args.noise_aug, ef])
        mf.flush()
        el = time.time() - t0
        if (k + 1) % 10 == 0 or k < 2 or k + 1 == len(todo):
            print("  {}/{}  {:.1f}s/video  eta {:.1f} h".format(
                k + 1, len(todo), el / (k + 1), el / (k + 1) * (len(todo) - k - 1) / 3600), flush=True)
    mf.close()
    print("done -> " + out)


if __name__ == "__main__":
    main()
