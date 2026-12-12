#!/bin/bash
#SBATCH --job-name=fine_tune_SVD_EF
#SBATCH --partition=gpu           	   # Specify GPU partition
#SBATCH --gres=gpu:A100:1             # Request 1 A100 GPU
#SBATCH --output=output_echonet_ef%j.log      # Output log file
#SBATCH --mem=64G                      # Memory allocation
#SBATCH --time=5-00:00:00
#SBATCH --error=error_ef%j.txt        # Save error to file with job ID
#SBATCH --account=ARASHKH_LAB_GPU      # Specify PI's account for job allocation

# Load necessary modules (if any)
module load cuda/11.7.1

# Initialize Conda
source $(dirname $(which conda))/../etc/profile.d/conda.sh

# Set the environment
conda activate pytorch-cuda

# ---------------------------------------------------------------------------
# Stage the dataset on node-local scratch.
#
# Training reads one random clip per sample straight off /dfs6b. That shared
# filesystem intermittently stalls: FFmpeg logged "Stream timeout triggered after
# 192500 ms" and the DataLoader died after its retries. Copying ~7 GB once at job
# start costs a couple of minutes and removes the shared filesystem from the
# training loop entirely -- every subsequent read is local disk.
#
# If $TMPDIR is not set or too small, comment this block out and set
# DATA_DIR="./EchoNet"; the in-script retry/backoff will cope with brief stalls,
# but staging is the actual fix.
# ---------------------------------------------------------------------------
SRC_DIR="./EchoNet"
DATA_DIR="${TMPDIR:-/tmp}/EchoNet"

if [ ! -d "$DATA_DIR/Videos" ]; then
    echo "staging dataset to $DATA_DIR ..."
    mkdir -p "$DATA_DIR"
    cp -r "$SRC_DIR"/. "$DATA_DIR"/ || { echo "staging failed; falling back to $SRC_DIR"; DATA_DIR="$SRC_DIR"; }
fi
echo "using dataset at $DATA_DIR ($(ls "$DATA_DIR/Videos" 2>/dev/null | wc -l) videos)"

# Same as finetune_echo.sh, with ejection-fraction control:
#   --condition_on_ef   each clip's EF rides in the motion_bucket_id slot of added_time_ids
#                       instead of the constant 127, and add_embedding becomes trainable
#   --ef_scale          EF spans ~10-80 while stock motion buckets span 0-255, so 3.0 puts
#                       the real EF range across most of what that embedding was trained on
#   --validation_ef     each validation sweeps these EF values from ONE fixed conditioning
#                       frame, writing step_N_ef_20.gif ... ef_80.gif -- if the control has
#                       been learned, contraction differs while the anatomy does not
python train_svd_echo_cond.py --pretrained_model_name_or_path="stabilityai/stable-video-diffusion-img2vid-xt"  --base_folder="$DATA_DIR" --dataset_type echonet --echonet_split TRAIN --seed=123 --mixed_precision="fp16"  --width=256 --height=256  --max_train_steps=20000  --num_frames=50 --output_dir="./output_echonet_ef" --checkpoints_total_limit=5  --gradient_accumulation_steps=8 --per_gpu_batch_size=1 --rotate_degrees=0 --vae_ckpt="./vae_gan.pth" --num_workers 0  --lr_scheduler=constant_with_warmup --condition_on_ef --ef_scale=3.0 --validation_ef="20,40,60,80"
