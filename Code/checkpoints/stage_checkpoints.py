"""Stage the inference-only checkpoints the evaluation code loads.

The training checkpoints on disk total ~44 GB, but more than two thirds of that is
optimizer state that inference never touches (`optimizer.bin` is 4.1 GB in
checkpoint-39500 and 8.4 GB in checkpoint-10000). This copies only what
`build_native_cache.py`, `ImageModel.py` and `generate_synthetic_videos.py` actually
open, which is ~14.8 GB, and writes a sha256 manifest so a copy can be verified later.

    python stage_checkpoints.py --dest D:\echo_release\checkpoints
    python stage_checkpoints.py --dest D:\echo_release\checkpoints --only private
    python stage_checkpoints.py --dest D:\echo_release\checkpoints --dry-run
    python stage_checkpoints.py --dest D:\echo_release\checkpoints --verify

Then point the evaluation code at it:

    set CKPT_ROOT=D:\echo_release\checkpoints

Every path below is preserved relative to CKPT_ROOT, because that is the layout the
scripts' defaults expect.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys

SRC_DEFAULT = os.environ.get("PROJECT_ROOT", "C:/Users/Arash")

# (relative path, which pipeline needs it, what loads it)
ITEMS = [
    # ---- private pipeline -------------------------------------------------------
    ("lpips_AE.pth", "private",
     "autoencoder, modified encoder; build_native_cache.py + ImageModel.py"),
    ("ddpm-512Epoch149/unet/config.json", "private", "LIDM, 64x64 latents"),
    ("ddpm-512Epoch149/unet/diffusion_pytorch_model.safetensors", "private",
     "LIDM weights"),
    ("SVD/outputs/lpips/checkpoint-39500/unet/config.json", "private",
     "LVDM, the final private checkpoint"),
    ("SVD/outputs/lpips/checkpoint-39500/unet/diffusion_pytorch_model.safetensors",
     "private", "LVDM weights"),
    ("SVD/outputs/simo_spatial_scaled/image_encoder", "private",
     "CLIPVisionModelWithProjection"),
    ("SVD/outputs/simo_spatial_scaled/feature_extractor", "private",
     "CLIPImageProcessor"),
    # ---- echonet pipeline -------------------------------------------------------
    ("ddpm-256pad/unet/config.json", "echonet", "LIDM, 32x32 latents"),
    ("ddpm-256pad/unet/diffusion_pytorch_model.safetensors", "echonet",
     "LIDM weights"),
    ("viewResult/echonet_gan/checkpoint-10000/unet/config.json", "echonet",
     "LVDM, EF-conditioned"),
    ("viewResult/echonet_gan/checkpoint-10000/unet/diffusion_pytorch_model.safetensors",
     "echonet", "LVDM weights"),
    ("VAE/vae_gan_224/checkpoints/vae_epoch_60.pth", "echonet",
     "decoder; generate_synthetic_videos.py --vae"),
]

# Not staged: the SVD base model (stabilityai/stable-video-diffusion-img2vid-xt),
# DINOv2 ViT-B/14 and StyleGAN-V's inception-2015-12-05.pkl all download on first use.


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def walk(src):
    """Every file under src (or src itself if it is a file), as relative paths."""
    if os.path.isfile(src):
        return [("", src)]
    out = []
    for base, _, files in os.walk(src):
        for f in sorted(files):
            full = os.path.join(base, f)
            out.append((os.path.relpath(full, src), full))
    return out


def size_mb(n):
    return "%.1f" % (n / (1 << 20))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC_DEFAULT,
                    help="where the checkpoints are now (default $PROJECT_ROOT)")
    ap.add_argument("--dest", required=True, help="CKPT_ROOT to create")
    ap.add_argument("--only", choices=["private", "echonet"],
                    help="stage one pipeline's weights only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="re-hash --dest against manifest.csv and report mismatches")
    ap.add_argument("--manifest", default=None,
                    help="manifest path (default <dest>/manifest.csv)")
    args = ap.parse_args()

    items = [i for i in ITEMS if args.only is None or i[1] == args.only]
    manifest = args.manifest or os.path.join(args.dest, "manifest.csv")

    if args.verify:
        if not os.path.isfile(manifest):
            sys.exit("no manifest at " + manifest)
        bad = missing = n = 0
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                n += 1
                p = os.path.join(args.dest, row["path"])
                if not os.path.isfile(p):
                    print("MISSING  " + row["path"]); missing += 1
                elif sha256(p) != row["sha256"]:
                    print("MISMATCH " + row["path"]); bad += 1
        print("\n%d entries, %d missing, %d mismatched" % (n, missing, bad))
        sys.exit(1 if (bad or missing) else 0)

    total = 0
    plan = []
    for rel, which, what in items:
        src = os.path.join(args.src, rel.replace("/", os.sep))
        if not os.path.exists(src):
            print("MISSING SOURCE  " + rel)
            continue
        for sub, full in walk(src):
            out_rel = os.path.join(rel.replace("/", os.sep), sub) if sub else rel.replace("/", os.sep)
            n = os.path.getsize(full)
            total += n
            plan.append((out_rel, full, n, which, what))

    print("%d files, %s MB total" % (len(plan), size_mb(total)))
    if args.dry_run:
        for out_rel, _, n, which, _ in plan:
            print("  %-9s %10s MB  %s" % (which, size_mb(n), out_rel))
        return

    rows = []
    for i, (out_rel, full, n, which, what) in enumerate(plan, 1):
        dst = os.path.join(args.dest, out_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("[%d/%d] %8s MB  %s" % (i, len(plan), size_mb(n), out_rel), flush=True)
        shutil.copy2(full, dst)
        rows.append({"path": out_rel.replace(os.sep, "/"), "bytes": n,
                     "pipeline": which, "loaded_by": what, "sha256": sha256(dst)})

    os.makedirs(os.path.dirname(manifest) or ".", exist_ok=True)
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "bytes", "pipeline", "loaded_by", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print("\nmanifest -> " + manifest)
    print("now:  set CKPT_ROOT=" + args.dest)


if __name__ == "__main__":
    main()
