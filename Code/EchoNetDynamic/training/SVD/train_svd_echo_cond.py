#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to fine-tune Stable Video Diffusion."""
import argparse
import csv
import random
import logging
import math
import os

# MUST precede "import cv2": OpenCV reads backend priorities at import time.
# GStreamer spawns its own threads and is NOT fork-safe, so DataLoader workers forked
# from a parent holding GStreamer state deadlock -- main process blocked in
# _data_queue.get(), workers idle, GPU at 0%, SLURM still reporting RUNNING.
# On this cluster the GStreamer path also lacks an AVI demuxer, so it was failing anyway.
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_GSTREAMER", "0")

import cv2
import shutil
from pathlib import Path
from urllib.parse import urlparse

import accelerate
import numpy as np
import PIL
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import RandomSampler
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from packaging import version
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from einops import rearrange

import diffusers
from diffusers import StableVideoDiffusionPipeline
from diffusers.models.lora import LoRALinearLayer
from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler, UNetSpatioTemporalConditionModel
from diffusers.image_processor import VaeImageProcessor
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils import check_min_version, deprecate, is_wandb_available, load_image
from diffusers.utils.import_utils import is_xformers_available

from torch.utils.data import Dataset

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.24.0.dev0")

# Video decoding happens inside the DataLoader workers; OpenCV's own thread pool
# would oversubscribe the CPU there, so keep it single-threaded.
cv2.setNumThreads(0)

logger = get_logger(__name__, log_level="INFO")

# copy from https://github.com/crowsonkb/k-diffusion.git
def rand_log_normal(shape, loc=0., scale=1., device='cpu', dtype=torch.float32):
    """Draws samples from an lognormal distribution."""
    u = torch.rand(shape, dtype=dtype, device=device) * (1 - 2e-7) + 1e-7
    return torch.distributions.Normal(loc, scale).icdf(u).exp()




import torch
import torch.nn.functional as nnF
import math
# Arash: Add function to apply a random transformation to all images of a video--------
def rotate_video_grid(video, degrees=10):
    # video: [F,C,H,W]
    Fm, C, H, W = video.shape
    device = video.device
    dtype = video.dtype

    angle = (torch.empty(1, device=device).uniform_(-degrees, degrees) * math.pi / 180.0).item()
    cos, sin = math.cos(angle), math.sin(angle)

    # affine matrix for rotation about center in normalized coords
    theta = torch.tensor([[cos, -sin, 0.0],
                          [sin,  cos, 0.0]], device=device, dtype=dtype).unsqueeze(0)  # [1,2,3]
    theta = theta.repeat(Fm, 1, 1)  # same transform, repeated per frame

    grid = nnF.affine_grid(theta, size=video.size(), align_corners=False)  # [F,H,W,2]
    out = nnF.grid_sample(video, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out
#--------------------------------------------------------------------------------------
class DummyDataset(Dataset):
    def __init__(self, base_folder: str, num_samples=305, width=1024, height=576, sample_frames=25,
                 rotate_degrees=180):
        """
        Args:
            num_samples (int): Number of samples in the dataset.
            channels (int): Number of channels, default is 3 for RGB.
        """
        self.num_samples = num_samples
        # Define the path to the folder containing video frames
        self.base_folder = base_folder
        self.folders = os.listdir(self.base_folder)
        self.channels = 3
        self.width = width
        self.height = height
        self.sample_frames = sample_frames
        self.rotate_degrees = rotate_degrees

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Args:
            idx (int): Index of the sample to return.
        Returns:
            dict: A dictionary containing the 'pixel_values' tensor of shape (16, channels, 320, 512).
        """
        max_attempts = 2  # Maximum number of attempts to retrieve a valid sample

        for attempt in range(max_attempts):
            try:
                # Randomly select a folder (representing a video) from the base folder
                chosen_folder = random.choice(self.folders)
                folder_path = os.path.join(self.base_folder, chosen_folder)
                frames = os.listdir(folder_path)
                # Sort the frames by name
                frames.sort()
                # Ensure the selected folder has at least `sample_frames` frames
                if len(frames) < self.sample_frames:
                    raise ValueError(
                        f"The selected folder '{chosen_folder}' contains fewer than `{self.sample_frames}` frames.")
                # Randomly select a start index for frame sequence
                start_idx = random.randint(0, len(frames) - self.sample_frames)
                selected_frames = frames[start_idx:start_idx + self.sample_frames]
                # Initialize a tensor to store the pixel values
                pixel_values = torch.empty((self.sample_frames, self.channels, self.height, self.width))
                # Load and process each frame
                for i, frame_name in enumerate(selected_frames):
                    frame_path = os.path.join(folder_path, frame_name)
                    with Image.open(frame_path).convert('RGB') as img:
                        # Resize the image and convert it to a tensor
                        img_resized = img.resize((self.width, self.height))
                        img_tensor = torch.from_numpy(np.array(img_resized)).float()
                        # Normalize the image by scaling pixel values to [-1, 1]
                        img_normalized = img_tensor / 127.5 - 1
                        # Rearrange channels if necessary
                        if self.channels == 3:
                            img_normalized = img_normalized.permute(
                                2, 0, 1)  # For RGB images
                        elif self.channels == 1:
                            img_normalized = img_normalized.mean(
                                dim=2, keepdim=True).permute(
                                2, 0, 1)  # For grayscale images
                        pixel_values[i] = img_normalized
                return {'pixel_values': rotate_video_grid(pixel_values, degrees=self.rotate_degrees)}  # Arash: Add random rotation to the code.
            except Exception as e:
                print(f"Error occurred for sample {idx}, attempt {attempt + 1}, chosen folder: {chosen_folder}")
                print(f"Error details: {str(e)}")
                if attempt == max_attempts - 1:
                    raise RuntimeError(f"Failed to retrieve a valid sample after {max_attempts} attempts.")

        # If no valid sample is found after max_attempts, raise an exception
        raise RuntimeError(f"Failed to retrieve a valid sample after {max_attempts} attempts.")


class EchoNetDataset(Dataset):
    """EchoNet-Dynamic loader that emits the exact same batches as `DummyDataset`.

    `base_folder` can be either the EchoNet root (a directory holding `Videos/`
    and, optionally, `FileList.csv`) or a directory of `.avi` files directly.
    Each item is a clip of `sample_frames` consecutive frames decoded straight
    from the `.avi`, resized to (width, height), scaled to [-1, 1] and randomly
    rotated -- i.e. {'pixel_values': FloatTensor[sample_frames, 3, H, W]}.
    """

    def __init__(self, base_folder: str, num_samples=None, width=1024, height=576, sample_frames=25,
                 frame_stride=1, split=None, rotate_degrees=180):
        """
        Args:
            base_folder (str): EchoNet root, or a folder of `.avi` files.
            num_samples (int): Clips drawn per epoch. Defaults to one per video.
            frame_stride (int): Temporal subsampling; 1 keeps native frame rate.
            split (str): Keep only this `FileList.csv` split (TRAIN/VAL/TEST).
        """
        self.base_folder = base_folder
        self.channels = 3
        self.width = width
        self.height = height
        self.sample_frames = sample_frames
        self.frame_stride = max(1, int(frame_stride))
        self.rotate_degrees = rotate_degrees

        # EchoNet ships its videos in a `Videos` subfolder; tolerate a flat folder too.
        video_dir = os.path.join(base_folder, "Videos")
        self.video_dir = video_dir if os.path.isdir(video_dir) else base_folder

        # Populated by _list_videos when FileList.csv is available.
        self.ef_by_name = {}
        self.videos = self._list_videos(split)
        if len(self.videos) == 0:
            raise ValueError(
                f"No .avi videos found in '{self.video_dir}'. Point --base_folder at the "
                "EchoNet root (the folder containing `Videos/`) or at a folder of .avi files."
            )
        self.num_samples = len(self.videos) if num_samples is None else num_samples
        # A few rows carry no EF; those clips fall back to this split's mean.
        self.default_ef = (sum(self.ef_by_name.values()) / len(self.ef_by_name)
                           if self.ef_by_name else 55.8)

    def ef_for(self, name):
        """Ejection fraction for one video, falling back to the split mean."""
        return self.ef_by_name.get(name, self.default_ef)

    def _list_videos(self, split):
        """Video file names, optionally restricted to one FileList.csv split."""
        file_list = os.path.join(self.base_folder, "FileList.csv")
        if split is not None and os.path.isfile(file_list):
            names = []
            with open(file_list, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("Split", "").strip().upper() != split.strip().upper():
                        continue
                    name = row["FileName"].strip()
                    # Depending on the release, FileName may or may not carry the extension.
                    if not name.lower().endswith(".avi"):
                        name += ".avi"
                    if os.path.isfile(os.path.join(self.video_dir, name)):
                        names.append(name)
                        try:
                            self.ef_by_name[name] = float(row.get("EF", ""))
                        except (TypeError, ValueError):
                            pass  # blank EF -> default_ef
            if len(names) > 0:
                return sorted(names)
            print(f"No usable rows for split '{split}' in {file_list}; falling back to every .avi on disk.")
        elif split is not None:
            print(f"'{file_list}' not found; ignoring --echonet_split and using every .avi on disk.")
        return sorted(f for f in os.listdir(self.video_dir) if f.lower().endswith(".avi"))

    def _load_clip(self, video_name):
        """Decode one random clip of `sample_frames` frames as [F, C, H, W] in [-1, 1]."""
        video_path = os.path.join(self.video_dir, video_name)
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise ValueError(f"Could not open video '{video_path}'.")
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Frames actually spanned by the clip once the stride is applied.
            span = (self.sample_frames - 1) * self.frame_stride + 1
            if total_frames < span:
                raise ValueError(
                    f"'{video_name}' has {total_frames} frames, fewer than the {span} needed for "
                    f"`{self.sample_frames}` frames at stride {self.frame_stride}."
                )
            start_idx = random.randint(0, total_frames - span)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

            pixel_values = torch.empty((self.sample_frames, self.channels, self.height, self.width))
            for i in range(self.sample_frames):
                ok, frame = cap.read()
                if not ok:
                    # CAP_PROP_FRAME_COUNT is only a hint on some encodings; retry another video.
                    raise ValueError(
                        f"'{video_name}' ran out of frames at index "
                        f"{start_idx + i * self.frame_stride} (header reported {total_frames})."
                    )
                # EchoNet frames are BGR uint8 (grayscale content stored across 3 channels).
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                else:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame.shape[0] != self.height or frame.shape[1] != self.width:
                    frame = _to_size(frame, self.width, self.height)
                img_tensor = torch.from_numpy(np.ascontiguousarray(frame)).float()
                # Normalize the image by scaling pixel values to [-1, 1]
                img_normalized = img_tensor / 127.5 - 1
                if self.channels == 3:
                    img_normalized = img_normalized.permute(2, 0, 1)  # For RGB images
                elif self.channels == 1:
                    img_normalized = img_normalized.mean(dim=2, keepdim=True).permute(2, 0, 1)
                pixel_values[i] = img_normalized

                # Skip over the frames the stride drops, without decoding them fully.
                # Not after the final frame -- those lie outside the clip and may not exist.
                if i < self.sample_frames - 1:
                    for _ in range(self.frame_stride - 1):
                        if not cap.grab():
                            raise ValueError(f"'{video_name}' ended early while striding.")
            return pixel_values
        finally:
            cap.release()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Args:
            idx (int): Index of the sample to return.
        Returns:
            dict: A dictionary containing the 'pixel_values' tensor of shape
                (sample_frames, channels, height, width).
        """
        max_attempts = 5  # A handful of videos are too short / fail to seek; just resample.
        chosen_video = None

        for attempt in range(max_attempts):
            try:
                # Randomly select a video from the dataset
                chosen_video = random.choice(self.videos)
                pixel_values = self._load_clip(chosen_video)
                return {
                    'pixel_values': rotate_video_grid(pixel_values, degrees=self.rotate_degrees),
                    # Whole-video EF. Valid as a clip label because a clip long enough to
                    # cover a cardiac cycle exhibits that video's contraction amplitude.
                    'ef': torch.tensor(self.ef_for(chosen_video), dtype=torch.float32),
                }
            except Exception as e:
                print(f"Error occurred for sample {idx}, attempt {attempt + 1}, chosen video: {chosen_video}")
                print(f"Error details: {str(e)}")

        # If no valid sample is found after max_attempts, raise an exception
        raise RuntimeError(f"Failed to retrieve a valid sample after {max_attempts} attempts.")


PAD_TO = 128   # EchoNet 112 padded with an 8px black border, then integer-upscaled


def _to_size(frame, width, height):
    """EchoNet 112 -> (width, height) with NO resampling error.

    Two exactly-invertible steps, identical to what the DDPM is trained on:
        112 --pad 8px--> 128 --NEAREST xN--> width
    Crop undoes the pad and block-averaging undoes the nearest upscale, so a
    generation returns to native 112 losslessly. Cubic (the original default) is NOT
    invertible: it band-limits the very speckle the VAE must reproduce, and needs a
    damped least-squares pseudo-inverse to undo even approximately.

    WHY 256 AND NOT 224: the SVD U-Net has 3 stride-2 downsamples, so its latent must
    be divisible by 8. 224 gives a 28x28 latent whose down path is 28->14->7->4; the
    up path then produces 8 where the skip connection is 7, and the concat in
    unet_3d_blocks.py raises "Expected size 8 but got size 7". Newer diffusers hides
    this by passing an explicit upsample_size, older versions do not -- so 224 is
    silently version-dependent. 256 -> 32x32 is divisible by 8 and safe everywhere.
    Safe sizes are multiples of 128: 128, 256, 384, 512.
    """
    h, w = frame.shape[:2]
    if (h, w) == (height, width):
        return frame
    if width == height and width % PAD_TO == 0 and h == w and h <= PAD_TO:
        pad = (PAD_TO - h) // 2
        if pad:
            frame = np.pad(frame, ((pad, pad), (pad, pad)) + ((0, 0),) * (frame.ndim - 2))
        f = width // PAD_TO
        return np.repeat(np.repeat(frame, f, axis=0), f, axis=1) if f > 1 else frame
    shrinking = h > height or w > width
    return cv2.resize(frame, (width, height),
                      interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


def load_video_frames(video_path, width, height, num_frames=1, start=0):
    """Frames from a video as PIL RGB images, resized to (width, height).

    Used to build validation conditioning images (and reference clips) from the
    same EchoNet .avi files the model is trained on.
    """
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video '{video_path}'.")
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(num_frames):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # same operator as training -- PIL's default resize is bicubic and would
            # hand the model conditioning frames from a different distribution.
            frames.append(Image.fromarray(_to_size(frame, width, height)))
    finally:
        cap.release()
    if len(frames) == 0:
        raise ValueError(f"Could not read any frames from '{video_path}'.")
    return frames


# resizing utils
# TODO: clean up later
def _resize_with_antialiasing(input, size, interpolation="bicubic", align_corners=True):
    h, w = input.shape[-2:]
    factors = (h / size[0], w / size[1])

    # First, we have to determine sigma
    # Taken from skimage: https://github.com/scikit-image/scikit-image/blob/v0.19.2/skimage/transform/_warps.py#L171
    sigmas = (
        max((factors[0] - 1.0) / 2.0, 0.001),
        max((factors[1] - 1.0) / 2.0, 0.001),
    )

    # Now kernel size. Good results are for 3 sigma, but that is kind of slow. Pillow uses 1 sigma
    # https://github.com/python-pillow/Pillow/blob/master/src/libImaging/Resample.c#L206
    # But they do it in the 2 passes, which gives better results. Let's try 2 sigmas for now
    ks = int(max(2.0 * 2 * sigmas[0], 3)), int(max(2.0 * 2 * sigmas[1], 3))

    # Make sure it is odd
    if (ks[0] % 2) == 0:
        ks = ks[0] + 1, ks[1]

    if (ks[1] % 2) == 0:
        ks = ks[0], ks[1] + 1

    input = _gaussian_blur2d(input, ks, sigmas)

    output = torch.nn.functional.interpolate(
        input, size=size, mode=interpolation, align_corners=align_corners)
    return output


def _compute_padding(kernel_size):
    """Compute padding tuple."""
    # 4 or 6 ints:  (padding_left, padding_right,padding_top,padding_bottom)
    # https://pytorch.org/docs/stable/nn.html#torch.nn.functional.pad
    if len(kernel_size) < 2:
        raise AssertionError(kernel_size)
    computed = [k - 1 for k in kernel_size]

    # for even kernels we need to do asymmetric padding :(
    out_padding = 2 * len(kernel_size) * [0]

    for i in range(len(kernel_size)):
        computed_tmp = computed[-(i + 1)]

        pad_front = computed_tmp // 2
        pad_rear = computed_tmp - pad_front

        out_padding[2 * i + 0] = pad_front
        out_padding[2 * i + 1] = pad_rear

    return out_padding


def _filter2d(input, kernel):
    # prepare kernel
    b, c, h, w = input.shape
    tmp_kernel = kernel[:, None, ...].to(
        device=input.device, dtype=input.dtype)

    tmp_kernel = tmp_kernel.expand(-1, c, -1, -1)

    height, width = tmp_kernel.shape[-2:]

    padding_shape: list[int] = _compute_padding([height, width])
    input = torch.nn.functional.pad(input, padding_shape, mode="reflect")

    # kernel and input tensor reshape to align element-wise or batch-wise params
    tmp_kernel = tmp_kernel.reshape(-1, 1, height, width)
    input = input.view(-1, tmp_kernel.size(0), input.size(-2), input.size(-1))

    # convolve the tensor with the kernel.
    output = torch.nn.functional.conv2d(
        input, tmp_kernel, groups=tmp_kernel.size(0), padding=0, stride=1)

    out = output.view(b, c, h, w)
    return out


def _gaussian(window_size: int, sigma):
    if isinstance(sigma, float):
        sigma = torch.tensor([[sigma]])

    batch_size = sigma.shape[0]

    x = (torch.arange(window_size, device=sigma.device,
         dtype=sigma.dtype) - window_size // 2).expand(batch_size, -1)

    if window_size % 2 == 0:
        x = x + 0.5

    gauss = torch.exp(-x.pow(2.0) / (2 * sigma.pow(2.0)))

    return gauss / gauss.sum(-1, keepdim=True)


def _gaussian_blur2d(input, kernel_size, sigma):
    if isinstance(sigma, tuple):
        sigma = torch.tensor([sigma], dtype=input.dtype)
    else:
        sigma = sigma.to(dtype=input.dtype)

    ky, kx = int(kernel_size[0]), int(kernel_size[1])
    bs = sigma.shape[0]
    kernel_x = _gaussian(kx, sigma[:, 1].view(bs, 1))
    kernel_y = _gaussian(ky, sigma[:, 0].view(bs, 1))
    out_x = _filter2d(input, kernel_x[..., None, :])
    out = _filter2d(out_x, kernel_y[..., None])

    return out


def export_to_video(video_frames, output_video_path, fps):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    h, w, _ = video_frames[0].shape
    video_writer = cv2.VideoWriter(
        output_video_path, fourcc, fps=fps, frameSize=(w, h))
    for i in range(len(video_frames)):
        img = cv2.cvtColor(video_frames[i], cv2.COLOR_RGB2BGR)
        video_writer.write(img)


def export_to_gif(frames, output_gif_path, fps):
    """
    Export a list of frames to a GIF.

    Args:
    - frames (list): List of frames (as numpy arrays or PIL Image objects).
    - output_gif_path (str): Path to save the output GIF.
    - duration_ms (int): Duration of each frame in milliseconds.

    """
    # Convert numpy arrays to PIL Images if needed
    pil_frames = [Image.fromarray(frame) if isinstance(
        frame, np.ndarray) else frame for frame in frames]

    pil_frames[0].save(output_gif_path.replace('.mp4', '.gif'),
                       format='GIF',
                       append_images=pil_frames[1:],
                       save_all=True,
                       duration=500,
                       loop=0)


def tensor_to_vae_latent(t, vae):
    video_length = t.shape[1]

    t = rearrange(t, "b f c h w -> (b f) c h w")
    latents = vae.encode(t).latent_dist.sample() 
    latents = rearrange(latents, "(b f) c h w -> b f c h w", f=video_length)
    latents = latents * vae.config.scaling_factor

    return latents
def vae_latent_to_tensor(latents, vae):
    b, f, c, h, w = latents.shape
    latents = latents / vae.config.scaling_factor
    latents = rearrange(latents, "b f c h w -> (b f) c h w")
    t = vae.decode(latents, num_frames = 1)
    t = rearrange(t, "(b f) c h w -> b f c h w", f=f)
    return t

def parse_args():
    parser = argparse.ArgumentParser(
        description="Script to train Stable Video Diffusion."
    )
    parser.add_argument(
        "--base_folder",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="echonet",
        choices=["echonet", "frames"],
        help=(
            "`echonet` reads EchoNet-Dynamic .avi videos from `--base_folder` (either its root,"
            " containing `Videos/`, or a flat folder of .avi files). `frames` reads the original"
            " layout of one subfolder of image frames per video."
        ),
    )
    parser.add_argument(
        "--echonet_split",
        type=str,
        default=None,
        help="Restrict EchoNet to one split from FileList.csv, e.g. TRAIN. Default: use every video.",
    )
    parser.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="Temporal subsampling for EchoNet clips; 1 keeps the native 50 fps.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Clips drawn per epoch. Defaults to one per EchoNet video (305 for `frames`).",
    )
    parser.add_argument(
        "--rotate_degrees",
        type=float,
        default=180.0,
        help="Max magnitude of the random per-clip rotation augmentation. 0 disables it.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--width",
        type=int,
        default=256,
        help="112 -> pad to 128 -> NEAREST x2. Exactly invertible, and a 32x32 latent, "
             "which the SVD U-Net requires (its latent must be divisible by 8; 224 "
             "gives 28x28 and crashes on older diffusers). Use multiples of 128.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=256,
        help="See --width. Must equal --width.",
    )
    parser.add_argument(
        "--vae_ckpt",
        type=str,
        default=r"C:\Users\Arash\VAE\vae_gan_224\checkpoints\vae_epoch_60.pth",
        help="Fine-tuned VAE weights. vae_gan_224 ep60 measures FVD 47.4 / FID 5.10 as a "
             "reconstruction floor, vs 248.7 / 83.4 for lpips_AE. Its ENCODER is "
             "bit-identical to stock, so the latents match what the DDPM is trained on. "
             "Pass 'stock' to skip loading and use the pretrained VAE unchanged.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=1,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_split",
        type=str,
        default="VAL",
        help=(
            "EchoNet split to draw validation conditioning frames from. Held out from training"
            " by default. Requires FileList.csv; otherwise falls back to all videos."
        ),
    )
    parser.add_argument(
        "--validation_image",
        type=str,
        default="demo.jpg",
        help="Conditioning image used for validation when --dataset_type is `frames`.",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=500,
        help=(
            "Run fine-tuning validation every X epochs. The validation process consists of running the text/image prompt"
            " multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--per_gpu_batch_size",
        type=int,
        default=1,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=500,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--conditioning_dropout_prob",
        type=float,
        default=0.1,
        help="Conditioning dropout probability. Drops out the conditionings (image and edit prompt) used in training InstructPix2Pix. See section 3.2.1 in the paper: https://arxiv.org/abs/2211.09800.",
    )
    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether or not to use 8-bit Adam from bitsandbytes.",
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--use_ema", action="store_true", help="Whether to use EMA model."
    )
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="The beta1 parameter for the Adam optimizer.",
    )
    parser.add_argument(
        "--adam_beta2",
        type=float,
        default=0.999,
        help="The beta2 parameter for the Adam optimizer.",
    )
    parser.add_argument(
        "--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use."
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer",
    )
    parser.add_argument(
        "--max_grad_norm", default=1.0, type=float, help="Max gradient norm."
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Whether or not to push the model to the Hub.",
    )
    parser.add_argument(
        "--hub_token",
        type=str,
        default=None,
        help="The token to use to push to the Model Hub.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="For distributed training: local_rank",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=2,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--condition_on_ef",
        action="store_true",
        help=(
            "Carry each clip's ejection fraction in the motion_bucket_id slot of"
            " added_time_ids instead of a constant. Stock SVD learned that slot as 'how much"
            " motion is in this clip', and EF is exactly that for echo, so the existing"
            " embedding is reused rather than a new conditioning path being introduced."
        ),
    )
    parser.add_argument(
        "--ef_scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to EF before it enters the motion slot. Stock motion buckets"
            " span 0-255 and EF spans ~10-80, so values above 1 spread EF across more of the"
            " range the embedding was trained on."
        ),
    )
    parser.add_argument(
        "--validation_ef",
        type=str,
        default="20,40,60,80",
        help=(
            "Comma-separated EF values swept at validation when --condition_on_ef is set."
            " The conditioning frame is held fixed so commanded EF is the only variable --"
            " if the model has learned the control, the sweep shows visibly different"
            " contraction at the same anatomy."
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention",
        action="store_true",
        help="Whether or not to use xformers.",
    )

    parser.add_argument(
        "--pretrain_unet",
        type=str,
        default=None,
        help="use weight for unet block",
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def download_image(url):
    original_image = (
        lambda image_url_or_path: load_image(image_url_or_path)
        if urlparse(image_url_or_path).scheme
        else PIL.Image.open(image_url_or_path).convert("RGB")
    )(url)
    return original_image


def main():
    args = parse_args()

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None",
            "0.15.0",
            message=(
                "Downloading 'non_ema' weights from revision branches of the Hub is deprecated. Please make sure to"
                " use `--variant=non_ema` instead."
            ),
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir)
    # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        # kwargs_handlers=[ddp_kwargs]
    )

    generator = torch.Generator(
        device=accelerator.device).manual_seed(args.seed)

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError(
                "Make sure to install wandb if you want to use it for logging during training.")
        import wandb

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    # Load img encoder, tokenizer and models.
    feature_extractor = CLIPImageProcessor.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="feature_extractor", revision=args.revision
    )
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="image_encoder", revision=args.revision
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant="fp16")
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        args.pretrained_model_name_or_path if args.pretrain_unet is None else args.pretrain_unet,
        subfolder="unet",
        low_cpu_mem_usage=True,
        variant="fp16"
    )
    
    
    
    
    # # New: VAE modification-------------------------------------------------------------------------------------
    # import torch.nn as nn   

    


    # dec = vae.decoder   # your TemporalDecoder instance

    # 1) Disable the global mid-stage attention (prevents global averaging at bottleneck)
    # # if hasattr(dec, "mid_block") and hasattr(dec.mid_block, "attentions") and len(dec.mid_block.attentions):
    #     # dec.mid_block.attentions[0] = nn.Identity()

    # 2) Add a small local refinement right before conv_out (two 3×3 + SiLU), then the original head
    # old_conv_out = dec.conv_out
    # in_ch = getattr(dec.conv_norm_out, "num_channels", 128)  # matches your dump

    # dec.conv_out = nn.Sequential(
        # nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
        # nn.SiLU(),
        # nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
        # old_conv_out,  # keep original projection and initialization
    # )
    
    if args.vae_ckpt and args.vae_ckpt.lower() != "stock":
        # map_location="cpu": the VAE is still on CPU here, and loading a ~400 MB
        # checkpoint straight to GPU only to copy it back wastes both.
        state_dict = torch.load(args.vae_ckpt, map_location="cpu")
        # If model was wrapped with DataParallel or Accelerator
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        # The encoder defines the latent space the U-Net learns to denoise. If it has
        # drifted from stock, this run's latents will not match the DDPM's -- so say so
        # loudly rather than discovering it at inference.
        # Compared BEFORE loading, against the still-stock weights already in memory:
        # loading a second copy of the VAE just to diff it costs ~200 MB of host RAM,
        # which the DataLoader workers then inherit when they fork.
        _d = 0.0
        for k, ref in vae.state_dict().items():
            if k.startswith("encoder.") or k.startswith("quant_conv"):
                _d = max(_d, float((ref.float() - state_dict[k].float().to(ref.device))
                                   .abs().max()))
        vae.load_state_dict(state_dict, strict=True)
        del state_dict          # ~400 MB; nothing below needs it
        print("VAE weights loaded:", os.path.basename(args.vae_ckpt))
        print("   encoder delta vs stock: {:.3e}".format(_d),
              "OK (latent space = stock)" if _d < 1e-6 else "*** ENCODER MOVED ***")
    else:
        print("VAE: stock (no fine-tuned weights loaded)")
    vae.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    print("Scaling factor before:",vae.config.scaling_factor)
    # vae.config.scaling_factor = 0.2628418286273914
    # print("Scaling factor after:",vae.config.scaling_factor)    
    # #New: VAE modification-------------------------------------------------------------------------------------

        
        
        
    
    
    
    
    
    
    
    
    
    

    # Freeze vae and image_encoder
    vae.requires_grad_(False)
    image_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move image_encoder and vae to gpu and cast to weight_dtype
    image_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)


    # Create EMA for the unet.
    if args.use_ema:
        ema_unet = EMAModel(unet.parameters(
        ), model_cls=UNetSpatioTemporalConditionModel, model_config=unet.config)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError(
                "xformers is not available. Make sure it is installed correctly")

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if args.use_ema:
                ema_unet.save_pretrained(os.path.join(output_dir, "unet_ema"))

            for i, model in enumerate(models):
                model.save_pretrained(os.path.join(output_dir, "unet"))

                # make sure to pop weight so that corresponding model is not saved again
                weights.pop()

        def load_model_hook(models, input_dir):
            if args.use_ema:
                load_model = EMAModel.from_pretrained(os.path.join(
                    input_dir, "unet_ema"), UNetSpatioTemporalConditionModel)
                ema_unet.load_state_dict(load_model.state_dict())
                ema_unet.to(accelerator.device)
                del load_model

            for i in range(len(models)):
                # pop models so that they are not loaded again
                model = models.pop()

                # load diffusers style into model
                load_model = UNetSpatioTemporalConditionModel.from_pretrained(
                    input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps *
            args.per_gpu_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    parameters_list = []

    # add_embedding maps added_time_ids (fps, motion_bucket_id, noise_aug) into the
    # timestep embedding. With EF riding in the motion slot it must be trainable, or the new
    # conditioning cannot reach the network.
    trainable_keys = ('temporal', 'spatial') + (('add_embedding',) if args.condition_on_ef else ())

    # Customize the parameters that need to be trained; if necessary, you can uncomment them yourself.
    for name, param in unet.named_parameters():
        if any(k in name for k in trainable_keys):
            parameters_list.append(param)
            param.requires_grad = True
        else:
            param.requires_grad = False
    optimizer = optimizer_cls(
        parameters_list,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # check parameters
    if accelerator.is_main_process:
        rec_txt1 = open('params_freeze.txt', 'w')
        rec_txt2 = open('params_train.txt', 'w')
        for name, para in unet.named_parameters():
            if para.requires_grad is False:
                rec_txt1.write(f'{name}\n')
            else:
                rec_txt2.write(f'{name}\n')
        rec_txt1.close()
        rec_txt2.close()

    # DataLoaders creation:
    args.global_batch_size = args.per_gpu_batch_size * accelerator.num_processes

    dataset_kwargs = dict(
        width=args.width,
        height=args.height,
        sample_frames=args.num_frames,
        rotate_degrees=args.rotate_degrees,
    )
    if args.num_samples is not None:
        dataset_kwargs["num_samples"] = args.num_samples

    if args.dataset_type == "echonet":
        train_dataset = EchoNetDataset(
            args.base_folder,
            frame_stride=args.frame_stride,
            split=args.echonet_split,
            **dataset_kwargs,
        )
    else:
        train_dataset = DummyDataset(args.base_folder, **dataset_kwargs)
    logger.info(f"Loaded {args.dataset_type} dataset from {args.base_folder}: {len(train_dataset)} samples/epoch")

    # Validation conditioning frames come from held-out EchoNet studies, and the same
    # studies are reused at every validation so successive samples are comparable.
    validation_videos = []
    if args.dataset_type == "echonet":
        val_source = EchoNetDataset(
            args.base_folder,
            width=args.width,
            height=args.height,
            sample_frames=args.num_frames,
            split=args.validation_split,
        )
        if args.validation_split and set(val_source.videos) & set(train_dataset.videos):
            logger.warning(
                f"Validation split '{args.validation_split}' overlaps the training videos "
                "(FileList.csv missing?). Validation samples will not be held out."
            )
        validation_videos = [
            os.path.join(val_source.video_dir, name)
            for name in val_source.videos[:max(1, args.num_validation_images)]
        ]
        logger.info(
            f"Validation conditions on {len(validation_videos)} video(s) from split "
            f"'{args.validation_split}': {[os.path.basename(v) for v in validation_videos]}"
        )

    sampler = RandomSampler(train_dataset)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=sampler,
        batch_size=args.per_gpu_batch_size,
        num_workers=args.num_workers,
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # Prepare everything with our `accelerator`. Arash: remove optimizer
    unet, optimizer, lr_scheduler, train_dataloader = accelerator.prepare(
        unet, optimizer, lr_scheduler, train_dataloader
    )

    if args.use_ema:
        ema_unet.to(accelerator.device)
        
    # attribute handling for models using DDP
    if isinstance(unet, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        unet = unet.module

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(
        args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers("SVDXtend", config=vars(args))

    # Train!
    total_batch_size = args.per_gpu_batch_size * \
        accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(
        f"  Instantaneous batch size per device = {args.per_gpu_batch_size}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    validation_ef_values = [float(v) for v in args.validation_ef.split(",") if v.strip()]
    if args.condition_on_ef:
        logger.info(
            f"EF conditioning ON (scale {args.ef_scale}). Training-set mean EF "
            f"{getattr(train_dataset, 'default_ef', float('nan')):.1f}; validation sweeps "
            f"{validation_ef_values}"
        )

    global_step = 0
    first_epoch = 0

    def encode_image(pixel_values):
        # pixel: [-1, 1]
        pixel_values = _resize_with_antialiasing(pixel_values, (224, 224))
        # We unnormalize it after resizing.
        pixel_values = (pixel_values + 1.0) / 2.0

        # Normalize the image with for CLIP input
        pixel_values = feature_extractor(
            images=pixel_values,
            do_normalize=True,
            do_center_crop=False,
            do_resize=False,
            do_rescale=False,
            return_tensors="pt",
        ).pixel_values

        pixel_values = pixel_values.to(
            device=accelerator.device, dtype=weight_dtype)
        image_embeddings = image_encoder(pixel_values).image_embeds
        return image_embeddings

    def _get_add_time_ids(
        fps,
        motion_bucket_id,
        noise_aug_strength,
        dtype,
        batch_size,
    ):
        passed_add_embed_dim = unet.config.addition_time_embed_dim * 3
        expected_add_embed_dim = unet.add_embedding.linear_1.in_features

        if expected_add_embed_dim != passed_add_embed_dim:
            raise ValueError(
                f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
            )

        if torch.is_tensor(noise_aug_strength):
            noise_aug_strength = noise_aug_strength.to(dtype=dtype).reshape(-1)
            if noise_aug_strength.numel() == 1:
                noise_aug_strength = noise_aug_strength.expand(batch_size)
            elif noise_aug_strength.numel() != batch_size:
                raise ValueError(
                    f"noise_aug_strength must have 1 or {batch_size} values, got {noise_aug_strength.numel()}."
                )

            add_time_ids = torch.empty(
                (batch_size, 3),
                dtype=dtype,
                device=noise_aug_strength.device,
            )
            add_time_ids[:, 0] = fps
            add_time_ids[:, 1] = motion_bucket_id
            add_time_ids[:, 2] = noise_aug_strength
        else:
            add_time_ids = torch.tensor(
                [[fps, motion_bucket_id, noise_aug_strength]], dtype=dtype
            )
            add_time_ids = add_time_ids.repeat(batch_size, 1)
        return add_time_ids

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            resume_global_step = global_step * args.gradient_accumulation_steps
            first_epoch = global_step // num_update_steps_per_epoch
            resume_step = resume_global_step % (
                num_update_steps_per_epoch * args.gradient_accumulation_steps)

    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(global_step, args.max_train_steps),
                        disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, args.num_train_epochs):
        unet.train()
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            # Skip steps until we reach the resumed step
            if args.resume_from_checkpoint and epoch == first_epoch and step < resume_step:
                if step % args.gradient_accumulation_steps == 0:
                    progress_bar.update(1)
                continue

            with accelerator.accumulate(unet):
                # first, convert images to latent space.
                pixel_values = batch["pixel_values"].to(weight_dtype).to(
                    accelerator.device, non_blocking=True
                )
                conditional_pixel_values = pixel_values[:, 0:1, :, :, :]

                latents = tensor_to_vae_latent(pixel_values, vae)

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                cond_sigmas = rand_log_normal(shape=[bsz,], loc=-3.0, scale=0.5).to(latents)
                noise_aug_strength = cond_sigmas
                cond_sigmas = cond_sigmas[:, None, None, None, None]
                conditional_pixel_values = \
                    torch.randn_like(conditional_pixel_values) * cond_sigmas + conditional_pixel_values
                conditional_latents = tensor_to_vae_latent(conditional_pixel_values, vae)[:, 0, :, :, :]
                conditional_latents = conditional_latents / vae.config.scaling_factor 

                # Sample a random timestep for each image
                # P_mean=0.7 P_std=1.6
                sigmas = rand_log_normal(shape=[bsz,], loc=0.7, scale=1.6).to(latents.device)
                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                sigmas = sigmas[:, None, None, None, None]
                noisy_latents = latents + noise * sigmas
                timesteps = torch.Tensor(
                    [0.25 * sigma.log() for sigma in sigmas]).to(accelerator.device)

                inp_noisy_latents = noisy_latents / ((sigmas**2 + 1) ** 0.5)

                # Get the text embedding for conditioning.
                encoder_hidden_states = encode_image(
                    pixel_values[:, 0, :, :, :].float())

                # Here I input a fixed numerical value for 'motion_bucket_id', which is not reasonable.
                # However, I am unable to fully align with the calculation method of the motion score,
                # so I adopted this approach. The same applies to the 'fps' (frames per second).
                # The motion slot carries this clip's EF when conditioning is on.
                motion_cond = 127
                if args.condition_on_ef and "ef" in batch:
                    motion_cond = batch["ef"].to(latents.device).float() * args.ef_scale

                added_time_ids = _get_add_time_ids(
                    7, # fixed
                    motion_cond,
                    noise_aug_strength, # noise_aug_strength == cond_sigmas
                    encoder_hidden_states.dtype,
                    bsz,
                )
                added_time_ids = added_time_ids.to(latents.device)

                # Conditioning dropout to support classifier-free guidance during inference. For more details
                # check out the section 3.2.1 of the original paper https://arxiv.org/abs/2211.09800.
                if args.conditioning_dropout_prob is not None:
                    random_p = torch.rand(
                        bsz, device=latents.device, generator=generator)
                    # Sample masks for the edit prompts.
                    prompt_mask = random_p < 2 * args.conditioning_dropout_prob
                    prompt_mask = prompt_mask.reshape(bsz, 1, 1)
                    # Final text conditioning.
                    null_conditioning = torch.zeros_like(encoder_hidden_states)
                    encoder_hidden_states = torch.where(
                        prompt_mask, null_conditioning.unsqueeze(1), encoder_hidden_states.unsqueeze(1))
                    # Sample masks for the original images.
                    image_mask_dtype = conditional_latents.dtype
                    image_mask = 1 - (
                        (random_p >= args.conditioning_dropout_prob).to(
                            image_mask_dtype)
                        * (random_p < 3 * args.conditioning_dropout_prob).to(image_mask_dtype)
                    )
                    image_mask = image_mask.reshape(bsz, 1, 1, 1)
                    # Final image conditioning.
                    conditional_latents = image_mask * conditional_latents

                # Concatenate the `conditional_latents` with the `noisy_latents`.
                conditional_latents = conditional_latents.unsqueeze(
                    1).repeat(1, noisy_latents.shape[1], 1, 1, 1)
                inp_noisy_latents = torch.cat(
                    [inp_noisy_latents, conditional_latents], dim=2)

                # check https://arxiv.org/abs/2206.00364(the EDM-framework) for more details.
                target = latents
                model_pred = unet(
                    inp_noisy_latents, timesteps, encoder_hidden_states, added_time_ids=added_time_ids).sample

                # Denoise the latents
                c_out = -sigmas / ((sigmas**2 + 1)**0.5)
                c_skip = 1 / (sigmas**2 + 1)
                denoised_latents = model_pred * c_out + c_skip * noisy_latents
                weighing = (1 + sigmas ** 2) * (sigmas**-2.0)
                
                
                
                # MSE loss
                loss = torch.mean(
                    (weighing.float() * (denoised_latents.float() -
                     target.float()) ** 2 ).reshape(target.shape[0], -1),
                    dim=1,
                )
                loss = loss.mean()

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(
                    loss.repeat(args.per_gpu_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                # Clip only on the step where gradients are actually applied -- with
                # gradient_accumulation_steps > 1, sync_gradients is False on the
                # intermediate micro-batches and clipping them would scale partial sums.
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if args.use_ema:
                    ema_unet.step(unet.parameters())
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if accelerator.is_main_process:
                    # save checkpoints!
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [
                                d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(
                                checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(
                                    checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(
                                    f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(
                                        args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(
                            args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")
                    # sample images!
                    if (
                        (global_step % args.validation_steps == 0)
                        or (global_step == 1)
                    ):
                        logger.info(
                            f"Running validation... \n Generating {args.num_validation_images} videos."
                        )
                        # create pipeline
                        if args.use_ema:
                            # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                            ema_unet.store(unet.parameters())
                            ema_unet.copy_to(unet.parameters())
                        # The models need unwrapping because for compatibility in distributed training mode.
                        pipeline = StableVideoDiffusionPipeline.from_pretrained(
                            args.pretrained_model_name_or_path,
                            unet=accelerator.unwrap_model(unet),
                            image_encoder=accelerator.unwrap_model(
                                image_encoder),
                            vae=accelerator.unwrap_model(vae),
                            revision=args.revision,
                            torch_dtype=weight_dtype,
                        )
                        pipeline = pipeline.to(accelerator.device)
                        pipeline.set_progress_bar_config(disable=True)

                        # run inference
                        val_save_dir = os.path.join(
                            args.output_dir, "validation_images")

                        if not os.path.exists(val_save_dir):
                            os.makedirs(val_save_dir)

                        with torch.autocast(
                            str(accelerator.device).replace(":0", ""), enabled=accelerator.mixed_precision == "fp16"
                        ):
                            # With EF conditioning the informative experiment is to hold the
                            # frame fixed and sweep commanded EF; otherwise keep the original
                            # one-sample-per-video loop.
                            if args.condition_on_ef:
                                val_jobs = [(0, ef) for ef in validation_ef_values]
                            else:
                                val_jobs = [(i, None) for i in range(args.num_validation_images)]

                            for val_img_idx, val_ef in val_jobs:
                                num_frames = args.num_frames
                                if validation_videos:
                                    video_path = validation_videos[
                                        val_img_idx % len(validation_videos)]
                                    conditioning_image = load_video_frames(
                                        video_path, args.width, args.height, num_frames=1)[0]
                                    # Dump the real clip once, as a reference for the samples.
                                    ref_file = os.path.join(
                                        val_save_dir, f"reference_val_img_{val_img_idx}.mp4")
                                    if not os.path.exists(ref_file.replace('.mp4', '.gif')):
                                        ref_frames = load_video_frames(
                                            video_path, args.width, args.height, num_frames=num_frames)
                                        export_to_gif(
                                            [np.array(f.convert('L')) for f in ref_frames],
                                            ref_file, 8)
                                else:
                                    conditioning_image = load_image(
                                        args.validation_image).resize((args.width, args.height))

                                video_frames = pipeline(
                                    conditioning_image,
                                    height=args.height,
                                    width=args.width,
                                    num_frames=num_frames,
                                    decode_chunk_size=1,
                                    motion_bucket_id=(127 if val_ef is None
                                                      else val_ef * args.ef_scale),
                                    fps=7,
                                    noise_aug_strength=0.02,
                                    # generator=generator,
                                ).frames[0]

                                tag = (f"val_img_{val_img_idx}" if val_ef is None
                                       else f"ef_{int(val_ef)}")
                                out_file = os.path.join(
                                    val_save_dir,
                                    f"step_{global_step}_{tag}.mp4",
                                )

                                for i in range(num_frames):
                                    img = video_frames[i].convert('L')
                                    video_frames[i] = np.array(img)
                                export_to_gif(video_frames, out_file, 8)

                        if args.use_ema:
                            # Switch back to the original UNet parameters.
                            ema_unet.restore(unet.parameters())

                        del pipeline
                        torch.cuda.empty_cache()

            logs = {"step_loss": loss.detach().item(
            ), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = accelerator.unwrap_model(unet)
        if args.use_ema:
            ema_unet.copy_to(unet.parameters())

        pipeline = StableVideoDiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            image_encoder=accelerator.unwrap_model(image_encoder),
            vae=accelerator.unwrap_model(vae),
            unet=unet,
            revision=args.revision,
        )
        pipeline.save_pretrained(args.output_dir)

        if args.push_to_hub:
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )
    accelerator.end_training()


if __name__ == "__main__":
    main()
