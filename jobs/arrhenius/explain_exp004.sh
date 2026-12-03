#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 12:00:00
#SBATCH -J explain-exp004
#SBATCH -o explain-exp004-%j.out
#SBATCH -e explain-exp004-%j.err

# Explain a finished CV run (default: BRCA exp004).
# Paths come from MOGHET_ROOT / PATHMOG_VENV. Pass the allocation at submit time:
#   sbatch -A <project> jobs/arrhenius/explain_exp004.sh
#
# Workflow: git pull on the cluster clone, then from any cwd:
#   export MOGHET_ROOT=/path/to/pathmog-multi-gpu/moghet
#   export RESULTS_DIR=$MOGHET_ROOT/results/brca_exp004_brca_bs32_full200_g2
#   sbatch jobs/arrhenius/explain_exp004.sh
#
# Optional: DATA_DIR, OUTPUT_DIR, PATIENTS (test|all), MAX_PATIENTS, TOPK, DEVICE

set -euo pipefail

if [[ -z "${MOGHET_ROOT:-}" ]]; then
  echo "ERROR: set MOGHET_ROOT to the moghet/ directory (git clone)." >&2
  exit 1
fi

RESULTS_DIR=${RESULTS_DIR:-$MOGHET_ROOT/results/brca_exp004_brca_bs32_full200_g2}
DATA_DIR=${DATA_DIR:-$MOGHET_ROOT/data/processed/BRCA}
OUTPUT_DIR=${OUTPUT_DIR:-$MOGHET_ROOT/results/explanations_exp004}
PATIENTS=${PATIENTS:-test}
TOPK=${TOPK:-20}
DEVICE=${DEVICE:-cuda}

module --quiet purge
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
# Optional venv; skip if unset
if [[ -n "${PATHMOG_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "$PATHMOG_VENV/bin/activate"
fi

cd "$MOGHET_ROOT"
mkdir -p "$OUTPUT_DIR"

CMD=(python -m interpretation.explain_run
  --results-dir "$RESULTS_DIR"
  --data-dir "$DATA_DIR"
  --output-dir "$OUTPUT_DIR"
  --patients "$PATIENTS"
  --topk "$TOPK"
  --device "$DEVICE")

if [[ -n "${MAX_PATIENTS:-}" ]]; then
  CMD+=(--max-patients "$MAX_PATIENTS")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
echo "Outputs in $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
