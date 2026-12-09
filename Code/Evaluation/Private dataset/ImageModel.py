# --- paths rewritten for the exported copy ------------------------------------
# This file is a copy of C:\Users\Arash\HumanEvaluation\ImageModel.py.
# Roots are absolute so it runs from any directory; override with the
# WORKDIR and PROJECT_ROOT environment variables if the data moves.
from diffusers import AutoencoderKLTemporalDecoder, DDPMScheduler, DDIMScheduler
import torch.nn as nn 
import torch 
from diffusers import UNet2DModel
import os
import torch
from safetensors.torch import load_file as load_safetensors
from huggingface_hub import hf_hub_download
import torchvision


class LatentImageModel():
    def __init__(self, model_link, device = "cuda", precision=torch.float16):
        self.device = device

        # Laoding VAE------------------------------------------------------------------------------------
        vae = AutoencoderKLTemporalDecoder.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt" , subfolder="vae", torch_dtype=torch.float16)
       

        # Replace the VAE's decoder with the modified one and fine-tuned weights
        checkpoint_path = r"C:\Users\Arash\lpips_AE.pth"
        state_dict = torch.load(checkpoint_path, map_location="cuda" if torch.cuda.is_available() else "cpu")

        # If model was wrapped with DataParallel or Accelerator
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        vae.load_state_dict(state_dict, strict=True)
        vae.eval().to(self.device)

        self.vae = vae

        self.vae.type(precision)

        print("✅ Fine-tuned VAE weights loaded successfully.")
        #------------------------------------------------------------------------------------------------

        # Load the latent diffusion model----------------------------------------------------------------
        self.unet =  UNet2DModel(
                    sample_size=64,  # Target resolution
                    in_channels=4,    # Grayscale echocardiograms
                    out_channels=4,

                    # More layers per block for better feature extraction
                    layers_per_block=2,

                    # Progressive channel increase with 5 downsampling stages for 512×512
                    # 512→256→128→64→32→16
                    block_out_channels=(128, 256, 384, 512, 640),

                    down_block_types=(
                        "DownBlock2D",        # 512→256 (no attention - too expensive)
                        "DownBlock2D",        # 256→128 (no attention - still large)
                        "DownBlock2D",    # 128→64  (start attention here)
                        "AttnDownBlock2D",    # 64→32   (attention for mid-level features)
                        "DownBlock2D",    # 32→16   (attention for high-level features)
                    ),

                    up_block_types=(
                        "UpBlock2D",      # 16→32   (mirror down path)
                        "AttnUpBlock2D",      # 32→64
                        "UpBlock2D",      # 64→128
                        "UpBlock2D",          # 128→256
                        "UpBlock2D",          # 256→512
                    ),

                    # Multi-head attention configuration
                    attention_head_dim=16,     # 8 or 16 works well for medical images

                    # Group normalization
                    norm_num_groups=32,

                    # Use scale_shift for better timestep conditioning
                    resnet_time_scale_shift="scale_shift",
                )
                        

        # Load pre-trained weights from the specified model link
        state_dict = load_safetensors(model_link, device=self.device)
        self.unet.load_state_dict(state_dict)
        self.unet.eval().to(self.device)

        self.scheduler = DDPMScheduler(
                        num_train_timesteps=1000,
                        prediction_type="v_prediction",
                        )

        self.timesteps = torch.LongTensor([999])

        #-----------------------------------------------------------------------------------------------

    def latent_to_image(self, latent):   
        latent = latent / self.vae.config.scaling_factor  # Scaling adjustment
        with torch.no_grad():       
            reconstructed_image = self.vae.decode(latent, num_frames=1).sample  # Decode the latent representation
        return reconstructed_image.clamp(-1, 1)  # Ensure the output is in the range [-1, 1]

    def generate(self, H=512, W=512, num_inference_steps=50, batch_size=1):
        # SD VAE downsamples by 8 → latent size (B,4,H/8,W/8)
        B = batch_size
        
        h, w = H // 8, W // 8

        # Start noise in latent space
        latents = torch.randn(B, 4, h, w, device=self.device, dtype=torch.float32) * self.vae.config.scaling_factor

        self.scheduler.set_timesteps(num_inference_steps, device=self.device)

        for t in self.scheduler.timesteps:
            # predict same target you trained on (epsilon or v)
            model_out = self.unet(latents, t).sample
            latents = self.scheduler.step(model_out, t, latents).prev_sample

        # Decode latents → pixels ([-1,1])
        imgs = self.latent_to_image(latents.half())
        imgs = (imgs.clamp(-1, 1) + 1) / 2  # [0,1]

        # to PIL and save grid
        to_pil = torchvision.transforms.ToPILImage()
        pil_list = [to_pil(img.cpu()).convert("L").convert("RGB") for img in imgs]

        
        del latents, imgs # free up memory
        
        return pil_list
    
    def to(self, device):
        self.device = device
        self.vae.to(device)
        self.unet.to(device)
    