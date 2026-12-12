#!/bin/bash
#SBATCH --job-name=fine_tune_SVD
#SBATCH --partition=gpu           	   # Specify GPU partition
#SBATCH --gres=gpu:A100:1             # Request 1 A100 GPU
#SBATCH --output=output_echonet%j.log         # Output log file          
#SBATCH --mem=64G                      # Memory allocation                    
#SBATCH --time=5-00:00:00
#SBATCH --error=error%j.txt           # Save error to file with job ID
#SBATCH --account=ARASHKH_LAB_GPU      # Specify PI's account for job allocation

# Load necessary modules (if any)
module load cuda/11.7.1

# Initialize Conda
source $(dirname $(which conda))/../etc/profile.d/conda.sh

# Set the environment
conda activate pytorch-cuda

# Run your command
python train_svd_echo.py --pretrained_model_name_or_path="stabilityai/stable-video-diffusion-img2vid-xt"  --base_folder="./EchoNet" --dataset_type echonet --echonet_split TRAIN --seed=123 --mixed_precision="fp16"  --width=256 --height=256  --max_train_steps=20000  --num_frames=50 --output_dir="./output_echonet_spatial_gan" --checkpoints_total_limit=5  --gradient_accumulation_steps=8 --per_gpu_batch_size=1 --rotate_degrees=0 --vae_ckpt="./vae_gan.pth" --num_workers 0  --lr_scheduler=constant_with_warmup      

