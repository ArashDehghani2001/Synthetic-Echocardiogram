#!/bin/bash
#SBATCH --job-name=fine_tune_SVD
#SBATCH --partition=gpu           	   # Specify GPU partition
#SBATCH --gres=gpu:A100:1             # Request 1 A100 GPU
#SBATCH --output=output_%j.log         # Output log file          
#SBATCH --mem=16G                      # Memory allocation                    
#SBATCH --time=2-00:00:00
#SBATCH --error=error_%j.txt           # Save error to file with job ID
#SBATCH --account=ARASHKH_LAB_GPU      # Specify PI's account for job allocation

# Load necessary modules (if any)
module load cuda/11.7.1

# Initialize Conda
source $(dirname $(which conda))/../etc/profile.d/conda.sh

# Set the environment
conda activate pytorch-cuda

# Run your command
python train_svd.py --pretrained_model_name_or_path="stabilityai/stable-video-diffusion-img2vid-xt"  --base_folder="./all_views" --seed=123 --mixed_precision="fp16"  --width=512 --height=512  --num_train_epochs=2000  --num_frames=25 --output_dir="./output_all" --checkpoints_total_limit=10  --gradient_accumulation_steps=4 --resume_from_checkpoint="latest" 

