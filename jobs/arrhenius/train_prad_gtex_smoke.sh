#!/usr/bin/env bash
#SBATCH -A naiss2026-4-2046-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -J prad-gtex-smoke
#SBATCH -o /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.out
#SBATCH -e /nobackup/proj/disk/protwin/shared/results/logs/%x-%j.err

# Smoke test for TCGA PRAD primary tumor vs GTEx prostate normal.
# Graphs must already be in $MOGHET_ROOT/data/processed/PRAD_gtex_cls.
# The trainer must include --cls-dirname (this repo after the Toil prep).

set -euo pipefail
mkdir -p /nobackup/proj/disk/protwin/shared/results/logs

if [[ -z "${MOGHET_ROOT:-}" ]]; then
  echo "ERROR: set MOGHET_ROOT to the moghet/ directory." >&2
  exit 1
fi

module --quiet purge
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
if [[ -n "${PATHMOG_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "$PATHMOG_VENV/bin/activate"
else
  source /nobackup/proj/disk/protwin/shared/apps/pathmog-venv/bin/activate
fi

cd "$MOGHET_ROOT"
python -m training.train_multi_gpu \
  --dataset PRAD \
  --task classification \
  --cls-dirname PRAD_gtex_cls \
  --smoke-test \
  --num-gpus 1 \
  --batch-size 8 \
  --accumulation-steps 1 \
  --amp bf16 \
  --output-suffix gtex
