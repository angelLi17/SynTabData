#!/bin/bash
# Generate the synthetic training set on Savio, then cut it into patches.
# Fill in the placeholders, then submit from the repository root:  sbatch scripts/savio_generate.sh
#SBATCH --job-name=syntab-generate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=savio3
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/generate_%j.out

set -euo pipefail

SCRATCH_DIR=/global/scratch/users/YOUR_USERNAME/tokenworks
CONFIG=W3DGE_SHALLOW_CONFIG
NUM_TABLETS=500
WORKERS=16

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tokenworks

mkdir -p "$SCRATCH_DIR" logs

python generate_tablets.py \
    --config "$CONFIG" \
    --num "$NUM_TABLETS" \
    --workers "$WORKERS" \
    --out "$SCRATCH_DIR/out_train" \
    --prefix train

python analysis/check_tablets.py "$SCRATCH_DIR/out_train" > "$SCRATCH_DIR/check_train.txt"

python analysis/make_patches.py "$SCRATCH_DIR/out_train" -o "$SCRATCH_DIR/patches_train"
