#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH --gpus=4
#SBATCH -t 24:00:00
#SBATCH -J pathmog-brca-amp
#SBATCH -o pathmog-brca-amp-%j.out
#SBATCH -e pathmog-brca-amp-%j.err

# Example BRCA CV with optional AMP + accumulation.
# Defaults: AMP=bf16 (GH200), ACCUMULATION_STEPS=4. Set AMP=off for full precision.
# Pass the allocation at submit time: sbatch -A <project> jobs/arrhenius/train_brca_amp_example.sh
#
#   export MOGHET_ROOT=/path/to/pathmog-multi-gpu/moghet
#   export PATHMOG_VENV=/path/to/pathmog-venv   # optional
#   export AMP=bf16 BATCH_SIZE=32 ACCUMULATION_STEPS=4
#   sbatch jobs/arrhenius/train_brca_amp_example.sh

set -euo pipefail

if [[ -z "${MOGHET_ROOT:-}" ]]; then
  echo "ERROR: set MOGHET_ROOT to the moghet/ directory (git clone)." >&2
  exit 1
fi

BATCH_SIZE=${BATCH_SIZE:-32}
ACCUMULATION_STEPS=${ACCUMULATION_STEPS:-4}
AMP=${AMP:-bf16}
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-200}
N_FOLDS=${N_FOLDS:-5}
SEED=${SEED:-24}
PATIENCE=${PATIENCE:-30}
NUM_GPUS=${NUM_GPUS:-4}
OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-exp_amp_${AMP}_bs${BATCH_SIZE}_acc${ACCUMULATION_STEPS}}

module --quiet purge
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
if [[ -n "${PATHMOG_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "$PATHMOG_VENV/bin/activate"
fi

cd "$MOGHET_ROOT"

python -m training.train_multi_gpu \
  --dataset BRCA \
  --num-gpus "$NUM_GPUS" \
  --batch-size "$BATCH_SIZE" \
  --accumulation-steps "$ACCUMULATION_STEPS" \
  --amp "$AMP" \
  --lr "$LR" \
  --epochs "$EPOCHS" \
  --n-folds "$N_FOLDS" \
  --seed "$SEED" \
  --patience "$PATIENCE" \
  --output-suffix "$OUTPUT_SUFFIX" \
  --verbosity quiet \
  --resume
