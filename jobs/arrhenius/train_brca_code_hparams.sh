#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH --gpus=4
#SBATCH -t 24:00:00
#SBATCH -J pathmog-brca-bs32
#SBATCH -o pathmog-brca-bs32-%j.out
#SBATCH -e pathmog-brca-bs32-%j.err

# BRCA run with the released training hyperparameters.
#   batch_size=32, lr=1e-4, epochs=200, n_folds=5, seed=24, patience=20
#   accumulation_steps=4 (override with ACCUMULATION_STEPS; not hardcoded)
#   amp=off unless AMP is set
# Pass the allocation at submit time:
#   sbatch -A <project> jobs/arrhenius/train_brca_code_hparams.sh
#
#   export MOGHET_ROOT=/path/to/pathmog-multi-gpu/moghet
#   export PATHMOG_VENV=/path/to/pathmog-venv   # optional

set -euo pipefail

if [[ -z "${MOGHET_ROOT:-}" ]]; then
  echo "ERROR: set MOGHET_ROOT to the moghet/ directory (git clone)." >&2
  exit 1
fi

BATCH_SIZE=${BATCH_SIZE:-32}
ACCUMULATION_STEPS=${ACCUMULATION_STEPS:-4}
AMP=${AMP:-off}
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-200}
N_FOLDS=${N_FOLDS:-5}
SEED=${SEED:-24}
PATIENCE=${PATIENCE:-20}
NUM_GPUS=${NUM_GPUS:-4}
OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-code_hparams_bs32}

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
