#!/usr/bin/env bash
#SBATCH -A naiss2026-4-2046-gpu
#SBATCH -p gpu
#SBATCH --gpus=4
#SBATCH -t 24:00:00
#SBATCH -J exp005-brca-bs48
#SBATCH -o /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.out
#SBATCH -e /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.err

# BRCA: batch 48 (128 and 64 OOM'd), patience 30, 4 GPUs
set -euo pipefail
mkdir -p /nobackup/proj/disk/protwin/shared/results/logs
module --quiet purge
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source /nobackup/proj/disk/protwin/shared/apps/pathmog-venv/bin/activate
cd /nobackup/proj/disk/protwin/shared/code/pathmog-multi-gpu/moghet

python -m training.train_multi_gpu \
  --dataset BRCA --num-gpus 4 \
  --batch-size 48 --lr 1e-4 --epochs 200 --n-folds 5 \
  --seed 24 --patience 30 \
  --output-suffix exp005_brca_bs48_p30_g4 \
  --verbosity quiet --resume
