#!/usr/bin/env bash
#SBATCH -A naiss2026-4-2046-gpu
#SBATCH -p gpu
#SBATCH --gpus=4
#SBATCH -t 24:00:00
#SBATCH -J pathmog-brca-bs32
#SBATCH -o /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.out
#SBATCH -e /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.err

# Canonical hparams from upstream train_hierarchical.py:
#   batch_size=32, lr=1e-4, epochs=200, n_folds=5, seed=24, patience=10
#   accumulation_steps=4 is hardcoded in fold_train.py
# Outer 20% hold-out + inner 5-fold KFold (same as released code).

set -euo pipefail
mkdir -p /nobackup/proj/disk/protwin/shared/results/logs

module --quiet purge
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
source /nobackup/proj/disk/protwin/shared/apps/pathmog-venv/bin/activate

cd /nobackup/proj/disk/protwin/shared/code/pathmog-multi-gpu/moghet

python -m training.train_multi_gpu \
  --dataset BRCA \
  --num-gpus 4 \
  --batch-size 32 \
  --lr 1e-4 \
  --epochs 200 \
  --n-folds 5 \
  --seed 24 \
  --patience 20 \
  --output-suffix code_hparams_bs32 \
  --verbosity quiet \
  --resume
