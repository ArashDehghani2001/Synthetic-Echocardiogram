"""Stage-2 latent image diffusion model (LIDM).

Trains a UNet2DModel to denoise 4-channel latents of a frozen SVD autoencoder.
Its samples are the conditioning frame the video model (stage 3) starts from.

One script, both datasets: --dataset private reads study folders of PNG/JPG at
512x512 (64x64 latents); --dataset echonet reads EchoNet-Dynamic .avi frames at
112 -> pad 128 -> NEAREST x2 -> 256 (32x32 latents). See README.md for the two
commands.

Ported from ImageModelTraining.ipynb with no change to the model, the objective,
or the data transforms.
"""

import argparse
import glob
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torchvision import transforms

from accelerate import Accelerator
from diffusers import (
    AutoencoderKLTemporalDecoder,
    DDPMPipeline,
    DDPMScheduler,
    UNet2DModel,
)
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from diffusers.utils import make_image_grid
from tqdm.auto import tqdm

SVD_REPO = "stabilityai/stable-video-diffusion-img2vid-xt"

# EchoNet reference statistics over 300 random VAL frames (whole-frame mean, 0-255).
# Printed next to each sample grid so brightness drift is visible during training.
REAL_FRAME_MEAN = 34.0
REAL_FRAME_SD = 7.8


# --------------------------------------------------------------------------- data


def _to_unit_range(t):
    return t * 2 - 1


class ImageDataset(Dataset):
    """Private dataset: <root>/<study>/*.png, resized to image_size, scaled to [-1, 1]."""

    def __init__(self, root, image_size, max_studies=None, max_images=None,
                 channels=3, augment=False):
        self.paths = []
        folders = sorted(os.listdir(root))
        if max_studies is not None:
            folders = folders[:max_studies]
        for name in folders:
            folder = os.path.join(root, name)
            if not os.path.isdir(folder):
                continue
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.paths.append(os.path.join(folder, fn))
        if max_images is not None:
            self.paths = self.paths[:max_images]
        if not self.paths:
            raise RuntimeError("no images found under " + root)

        steps = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        if augment:
            steps += [transforms.RandomHorizontalFlip(p=0.3),
                      transforms.RandomVerticalFlip(p=0.3)]
        steps.append(_to_unit_range)
        self.transform = transforms.Compose(steps)
        self.channels = channels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.channels == 1:
            img = img.convert("L")
        return self.transform(img)


def unpad_to_native(x, native=112, pad_size=128):
    """[..., S, S] -> [..., native, native]: the exact inverse of the EchoNet transform.

    Block-averages away the integer NEAREST upsample, then crops the black border.
    Both steps are exact, so this returns the original 112 pixels. It is NOT a centre
    crop -- cropping S -> native directly returns a zoomed-in fragment of the heart.
    Apply it to anything decoded from a latent before scoring or handing to the SVD.
    """
    s = x.shape[-1]
    if s == native:
        return x
    f = s // pad_size
    if f > 1:
        x = x.reshape(*x.shape[:-2], pad_size, f, pad_size, f).mean(dim=(-3, -1))
    off = (pad_size - native) // 2
    return x[..., off:off + native, off:off + native]


class EchoNetFrameDataset(Dataset):
    """Every frame of every video in one EchoNet-Dynamic split, read on demand."""

    def __init__(self, root, image_size, split="TRAIN", native=112, pad_size=128,
                 max_videos=None, max_images=None, channels=3):
        import cv2
        import pandas as pd
        cv2.setNumThreads(0)  # each worker gets its own pool; uncapped this oversubscribes
        self._cv2 = cv2

        self.video_dir = os.path.join(root, "Videos")
        file_list = pd.read_csv(os.path.join(root, "FileList.csv"))
        if split is not None:
            file_list = file_list[file_list["Split"] == split]
        if max_videos is not None:
            file_list = file_list.iloc[:max_videos]
        self.names = file_list["FileName"].tolist()
        counts = file_list["NumberOfFrames"].to_numpy().astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        total = int(self.offsets[-1])
        self.length = total if max_images is None else min(max_images, total)

        # 112 --pad--> pad_size --NEAREST xN--> image_size. Both steps invert exactly,
        # so unpad_to_native recovers the original pixels. Padding straight to
        # image_size instead would leave the heart at 112 px and spend most of the
        # latent on a black border.
        pad = (pad_size - native) // 2
        up = image_size // pad_size
        if image_size != pad_size * up:
            raise ValueError("image_size must be an integer multiple of pad_size, got "
                             "{} vs {}".format(image_size, pad_size))
        steps = []
        if pad > 0:
            steps.append(transforms.Pad(pad, fill=0))
        if up > 1:
            steps.append(transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.NEAREST))
        steps += [transforms.ToTensor(), _to_unit_range]
        self.transform = transforms.Compose(steps)

        self.channels = channels
        self._cap = None
        self._cap_vid = -1

    def __len__(self):
        return self.length

    def _get_cap(self, vid):
        if self._cap is None or self._cap_vid != vid:
            if self._cap is not None:
                self._cap.release()
            self._cap = self._cv2.VideoCapture(
                os.path.join(self.video_dir, self.names[vid] + ".avi"))
            self._cap_vid = vid
        return self._cap

    def __getitem__(self, idx):
        idx = int(idx)
        vid = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        frame_idx = int(idx - self.offsets[vid])
        cap = self._get_cap(vid)
        cap.set(self._cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("could not read {}.avi frame {}".format(
                    self.names[vid], frame_idx))
        img = Image.fromarray(self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB))
        if self.channels == 1:
            img = img.convert("L")
        return self.transform(img)

    def __del__(self):
        cap = getattr(self, "_cap", None)
        if cap is not None:
            cap.release()

    def __getstate__(self):
        # cv2.VideoCapture is not picklable and each worker needs its own handle.
        state = self.__dict__.copy()
        state["_cap"] = None
        state["_cap_vid"] = -1
        return state


# ---------------------------------------------------------------------------- vae


def load_vae(ckpt_path, check_encoder_is_stock, device):
    """Frozen autoencoder whose latent space the LIDM learns to generate.

    The encoder is what fixes that space. A LIDM trained against one encoder is not
    usable with another, so the checkpoint here must be the same one the video model
    and the evaluation code load.
    """
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        SVD_REPO, subfolder="vae", torch_dtype=torch.float16)
    state = torch.load(ckpt_path, map_location="cpu")
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    vae.load_state_dict(state, strict=True)
    vae.eval().to(device)
    vae.requires_grad_(False)
    print("VAE: {}  (scaling_factor {})".format(
        os.path.basename(ckpt_path), vae.config.scaling_factor))

    if check_encoder_is_stock:
        stock = AutoencoderKLTemporalDecoder.from_pretrained(
            SVD_REPO, subfolder="vae", variant="fp16",
            torch_dtype=torch.float16).state_dict()
        cur = vae.state_dict()
        keys = [k for k in stock
                if k.startswith("encoder.") or k.startswith("quant_conv")]
        delta = max(float((stock[k].float() - cur[k].float().cpu()).abs().max())
                    for k in keys)
        print("  encoder delta vs stock: {:.3e}  {}".format(
            delta, "OK" if delta < 1e-6 else "*** MISMATCH ***"))
        if delta >= 1e-6:
            raise RuntimeError(
                "--check-encoder-is-stock was set but this checkpoint's encoder "
                "differs from stock SVD, so its latent space is not the stock one.")
    return vae


def image_to_latent(vae, image):
    with torch.no_grad():
        latent = vae.encode(image).latent_dist.sample()
    return latent * vae.config.scaling_factor


def latent_to_image(vae, latent):
    with torch.no_grad():
        img = vae.decode(latent / vae.config.scaling_factor, num_frames=1).sample
    return img.clamp(-1, 1)


# --------------------------------------------------------------------------- unet


def build_unet(latent_size):
    return UNet2DModel(
        sample_size=latent_size,  # 64 private / 32 EchoNet -- the only field that differs
        in_channels=4,
        out_channels=4,
        layers_per_block=2,
        block_out_channels=(128, 256, 384, 512, 640),
        down_block_types=(
            "DownBlock2D",
            "DownBlock2D",
            "DownBlock2D",
            "AttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "AttnUpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
        ),
        attention_head_dim=16,
        norm_num_groups=32,
        resnet_time_scale_shift="scale_shift",
    )


def find_latest_checkpoint(output_dir):
    """Highest-epoch `<output_dir>Epoch{N}` folder with a complete unet/.

    A folder counts only if both config.json and the .safetensors file are there, so a
    run interrupted mid-save is skipped in favour of the next-highest complete one.
    """
    base = os.path.basename(output_dir)
    parent = os.path.dirname(output_dir) or "."
    pattern = re.compile(re.escape(base) + r"Epoch(\d+)$")
    found = []
    for path in glob.glob(os.path.join(parent, base + "Epoch*")):
        m = pattern.match(os.path.basename(path))
        if not os.path.isdir(path) or not m:
            continue
        unet = os.path.join(path, "unet")
        complete = (os.path.isfile(os.path.join(unet, "config.json"))
                    and os.path.isfile(os.path.join(
                        unet, "diffusion_pytorch_model.safetensors")))
        found.append((int(m.group(1)), path, complete))
    complete = sorted(c for c in found if c[2])
    if not complete:
        if found:
            raise RuntimeError(
                "checkpoint folder(s) exist but none have a complete unet/: "
                + ", ".join("{} (epoch {})".format(p, e) for e, p, _ in found))
        return None, None
    epoch, path, _ = complete[-1]
    skipped = [e for e, _, ok in found if not ok and e > epoch]
    if skipped:
        print("  note: epoch(s) {} look incomplete (interrupted save?); "
              "using epoch {}".format(skipped, epoch))
    return epoch, path


# ----------------------------------------------------------------------- sampling


@torch.no_grad()
def save_sample_grid(args, epoch, unet, scheduler, vae, device, num_inference_steps=50):
    unet.eval()
    size = unet.config.sample_size
    h, w = size if isinstance(size, (list, tuple)) else (size, size)
    if (h, w) != (args.latent_size, args.latent_size):
        raise ValueError("UNet sample_size={} does not match latent size {}".format(
            (h, w), args.latent_size))

    latents = torch.randn(args.eval_batch_size, unet.config.in_channels, h, w,
                          device=device, dtype=torch.float32)
    scheduler.set_timesteps(num_inference_steps, device=device)
    for t in scheduler.timesteps:
        latents = scheduler.step(unet(latents, t).sample, t, latents).prev_sample

    imgs = latent_to_image(vae, latents.to(dtype=next(vae.parameters()).dtype))
    imgs = (imgs.clamp(-1, 1) + 1) / 2

    if args.dataset == "echonet":
        # Brightness drift against the real-frame statistics above, over the content
        # region only (the padding border excluded).
        pad = (args.image_size - args.native_size * (args.image_size // args.pad_size)) // 2
        content = imgs[..., pad:imgs.shape[-2] - pad, pad:imgs.shape[-1] - pad] * 255.0
        means = content.mean(dim=(1, 2, 3))
        z = (means - REAL_FRAME_MEAN) / REAL_FRAME_SD
        print("  sample brightness: "
              + ", ".join("{:.1f}".format(float(v)) for v in means)
              + "   (real {:.1f} +/- {:.1f};  z = ".format(REAL_FRAME_MEAN, REAL_FRAME_SD)
              + ", ".join("{:+.1f}".format(float(v)) for v in z) + ")")

    to_pil = torchvision.transforms.ToPILImage()
    rows = 2 if args.eval_batch_size >= 2 else 1
    grid = make_image_grid([to_pil(i.cpu()) for i in imgs],
                           rows=rows, cols=max(1, args.eval_batch_size // rows))
    out_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(out_dir, exist_ok=True)
    grid.save(os.path.join(out_dir, "{:04d}.png".format(epoch)))
    unet.train()


# ----------------------------------------------------------------------- training


def train(args, unet, vae, scheduler, dataloader, optimizer, lr_scheduler, first_epoch):
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.grad_accum,
        log_with="tensorboard",
        project_dir=os.path.join(args.output_dir, "logs"),
    )
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "training_loss.txt")
    if accelerator.is_main_process:
        accelerator.init_trackers("lidm")

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler)
    vae.to(accelerator.device)
    vae_dtype = next(vae.parameters()).dtype
    ema = EMAModel(unet.parameters(), decay=args.ema_decay)

    print("device: {}   epochs {}..{}".format(
        accelerator.device, first_epoch + 1, args.epochs - 1))
    global_step = 0
    for epoch in range(first_epoch + 1, args.epochs):
        epoch_loss = 0.0
        bar = tqdm(total=len(dataloader), disable=not accelerator.is_local_main_process)
        bar.set_description("Epoch {}".format(epoch))

        for batch in dataloader:
            latents = image_to_latent(
                vae, batch.to(accelerator.device, dtype=vae_dtype))
            if latents.shape[-2:] != (args.latent_size, args.latent_size):
                raise ValueError(
                    "VAE produced latent {}, expected {}x{} from {}x{} images".format(
                        tuple(latents.shape), args.latent_size, args.latent_size,
                        args.image_size, args.image_size))

            noise = torch.randn(latents.shape, device=latents.device, dtype=latents.dtype)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps, (latents.shape[0],),
                device=latents.device, dtype=torch.int64)
            noisy = scheduler.add_noise(latents, noise, timesteps)

            with accelerator.accumulate(unet):
                v_pred = unet(noisy, timesteps, return_dict=False)[0]

                # v-prediction target: v = alpha_t * eps - sigma_t * x0,
                # with x0 recovered as (x_t - sigma_t * eps) / alpha_t.
                alpha_cumprod = scheduler.alphas_cumprod.to(noisy.device)
                a_t = alpha_cumprod[timesteps].sqrt()
                s_t = (1.0 - alpha_cumprod[timesteps]).sqrt()
                while a_t.ndim < noisy.ndim:
                    a_t = a_t.unsqueeze(-1)
                    s_t = s_t.unsqueeze(-1)
                x0 = (noisy - s_t * noise) / a_t
                v_target = a_t * noise - s_t * x0

                loss = F.mse_loss(v_pred.float(), v_target.float())
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                ema.step(unet.parameters())

            bar.update(1)
            logs = {"loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
            bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            global_step += 1
            epoch_loss += logs["loss"]

        avg = epoch_loss / max(1, len(dataloader))
        print("Epoch {} average loss: {}".format(epoch, avg))

        if accelerator.is_main_process:
            with open(log_file, "a") as f:
                f.write("Epoch {}: {}\n".format(epoch, avg))

            # Sample and checkpoint from the EMA weights, then restore the live ones.
            ema.store(unet.parameters())
            ema.copy_to(unet.parameters())
            unwrapped = accelerator.unwrap_model(unet)
            pipeline = DDPMPipeline(unet=unwrapped, scheduler=scheduler)
            if epoch % args.save_image_epochs == 0 or epoch == args.epochs - 1:
                print("Sampling...")
                save_sample_grid(args, epoch, unwrapped, scheduler, vae,
                                 accelerator.device)
            if epoch % args.save_model_epochs == 0 or epoch == args.epochs - 1:
                pipeline.save_pretrained(args.output_dir + "Epoch" + str(epoch))
            ema.restore(unet.parameters())
            vae.to(accelerator.device)

    accelerator.end_training()


# --------------------------------------------------------------------------- main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["private", "echonet"], required=True)
    p.add_argument("--data-root", required=True,
                   help="private: parent of the study folders; "
                        "echonet: the EchoNet-Dynamic directory holding FileList.csv")
    p.add_argument("--vae-ckpt", required=True,
                   help="frozen autoencoder whose latent space is learned")
    p.add_argument("--output-dir", required=True,
                   help="checkpoints go to <output-dir>Epoch{N}/")
    p.add_argument("--image-size", type=int, default=None,
                   help="default 512 (private) / 256 (echonet)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="default 64 (both datasets)")
    p.add_argument("--grad-accum", type=int, default=None,
                   help="default 4 (both datasets)")
    p.add_argument("--epochs", type=int, default=None, help="default 200 (private) / 30 (echonet)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-warmup-steps", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--mixed-precision", default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--save-image-epochs", type=int, default=1)
    p.add_argument("--save-model-epochs", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="continue from the highest complete <output-dir>Epoch{N}/ "
                        "(UNet weights only: optimizer, LR position and EMA restart)")
    p.add_argument("--augment", action="store_true",
                   help="private only: random H/V flip at p=0.3 (off in the released run)")
    p.add_argument("--max-studies", type=int, default=232,
                   help="private only: study folders to read, in sorted order")
    p.add_argument("--max-images", type=int, default=None, help="cap the frame count")
    p.add_argument("--max-videos", type=int, default=None, help="echonet only")
    p.add_argument("--split", default="TRAIN", help="echonet only")
    p.add_argument("--native-size", type=int, default=112, help="echonet only")
    p.add_argument("--pad-size", type=int, default=128, help="echonet only")
    p.add_argument("--check-encoder-is-stock", action="store_true",
                   help="echonet: assert the VAE encoder is bit-identical to stock SVD")
    args = p.parse_args()

    defaults = {"private": (512, 64, 4), "echonet": (256, 64, 4)}[args.dataset]
    if args.epochs is None:
        args.epochs = 200 if args.dataset == "private" else 30
    if args.image_size is None:
        args.image_size = defaults[0]
    if args.batch_size is None:
        args.batch_size = defaults[1]
    if args.grad_accum is None:
        args.grad_accum = defaults[2]
    if args.image_size % 8:
        raise SystemExit("--image-size must be divisible by 8 for the VAE")
    args.latent_size = args.image_size // 8
    if args.latent_size % 16:
        # Five down blocks, four downsamplers: the latent is reduced 16x.
        raise SystemExit("latent size {} must be a multiple of 16 (image-size {})".format(
            args.latent_size, args.image_size))
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.dataset == "private":
        dataset = ImageDataset(args.data_root, args.image_size,
                               max_studies=args.max_studies,
                               max_images=args.max_images, augment=args.augment)
        print("studies <= {}   frames: {}".format(args.max_studies, len(dataset)))
    else:
        dataset = EchoNetFrameDataset(args.data_root, args.image_size,
                                      split=args.split, native=args.native_size,
                                      pad_size=args.pad_size,
                                      max_videos=args.max_videos,
                                      max_images=args.max_images)
        print("{} videos: {}   frames: {}".format(
            args.split, len(dataset.names), len(dataset)))
    sample = dataset[0]
    print("sample: {}  range [{:.2f}, {:.2f}]".format(
        tuple(sample.shape), sample.min(), sample.max()))

    vae = load_vae(args.vae_ckpt, args.check_encoder_is_stock, device)

    unet = build_unet(args.latent_size)
    first_epoch = -1
    if args.resume:
        first_epoch, path = find_latest_checkpoint(args.output_dir)
        if first_epoch is None:
            print("no {}Epoch* checkpoint -- training from scratch".format(
                args.output_dir))
            first_epoch = -1
        else:
            unet = UNet2DModel.from_pretrained(os.path.join(path, "unet"))
            loaded = unet.config.sample_size
            if isinstance(loaded, (list, tuple)):
                loaded = loaded[0]
            if loaded != args.latent_size:
                raise SystemExit(
                    "checkpoint sample_size={} but this run needs {}; use a matching "
                    "latent-space checkpoint or drop --resume".format(
                        loaded, args.latent_size))
            print("resuming from {} -- continuing at epoch {}".format(path, first_epoch + 1))
    print("UNet parameters: {:.1f} M".format(
        sum(p.numel() for p in unet.parameters()) / 1e6))

    scheduler = DDPMScheduler(num_train_timesteps=1000, prediction_type="v_prediction")

    indices = np.random.choice(len(dataset), size=len(dataset), replace=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                            sampler=SubsetRandomSampler(indices),
                            num_workers=args.num_workers)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=len(dataloader) * args.epochs,
    )

    train(args, unet, vae, scheduler, dataloader, optimizer, lr_scheduler, first_epoch)


if __name__ == "__main__":
    main()
