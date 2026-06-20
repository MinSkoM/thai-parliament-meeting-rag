#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# SLURM batch job — End-to-end pipeline validation on LANTA
#
# Evaluates the RAG system on the held-out 10% validation split and reports:
#   Score = 0.45 × SS  +  0.35 × ROUGE-L  +  0.20 × IoU
#
# Submit : sbatch run_validation.sh
# Monitor: tail -f logs/val_<JOB_ID>.out
# Results: logs/validation_results.json  (per-query breakdown)
# ---------------------------------------------------------------------------

#SBATCH --job-name=parliament-validation
#SBATCH --account=zz991017
#SBATCH --output=logs/val_%j.out
#SBATCH --error=logs/val_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -euo pipefail

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

module purge
module load Miniforge3/25.3.0-3

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parliament_env

# ── Python path ─────────────────────────────────────────────────────────────
# Required so "from src.X import Y" resolves from the project root.
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"

# ── HuggingFace — strict offline mode ───────────────────────────────────────
# Compute nodes have no internet. Force all HF libraries to read from ./models/
# and never attempt a network connection (which would hang indefinitely).
export HF_HOME="${SLURM_SUBMIT_DIR}/models/.hf_cache"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

# ── Lustre I/O tuning ────────────────────────────────────────────────────────
# Reduce metadata overhead on the Lustre parallel filesystem.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TOKENIZERS_PARALLELISM=false

PYTHON=~/.conda/envs/parliament_env/bin/python

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║            Parliament RAG — Validation Job                  ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo " Job ID      : ${SLURM_JOB_ID}"
echo " Node        : $(hostname)"
echo " GPU(s)      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo " Python      : $($PYTHON --version)"
echo " Working dir : $(pwd)"
echo " Start time  : $(date)"
echo "──────────────────────────────────────────────────────────────"

# ---------------------------------------------------------------------------
# Preflight checks — fail fast before wasting GPU time
# ---------------------------------------------------------------------------

echo ""
echo "[preflight] Checking required paths …"

REQUIRED_PATHS=(
    "data/train_set.json"
    "data/index/embeddings.npy"
    "data/index/corpus.pkl"
    "retrieval_config.json"
    "models/qwen7b-parliament-merged/config.json"
    "models/bge-m3/config.json"
)

ALL_OK=1
for path in "${REQUIRED_PATHS[@]}"; do
    if [ -e "${path}" ]; then
        echo "  ✓  ${path}"
    else
        echo "  ✗  MISSING: ${path}" >&2
        ALL_OK=0
    fi
done

if [ "${ALL_OK}" -eq 0 ]; then
    echo "" >&2
    echo "ERROR: One or more required paths are missing. Aborting." >&2
    exit 1
fi

# Optional — Tier-1 7B classifier. If absent, the pipeline falls back to the
# keyword classifier (still functional, lower accuracy).
if [ -e "models/qwen7b-parliament-merged/config.json" ]; then
    echo "  ✓  models/qwen7b-parliament-merged/config.json (Tier-1 classifier)"
else
    echo "  !  models/qwen7b-parliament-merged absent — Tier-1 will use keyword fallback"
fi

# ---------------------------------------------------------------------------
# Run validation
# ---------------------------------------------------------------------------

echo ""
echo "[validation] Running validate_system.py …"
echo "  Metric weights : SS=0.45  ROUGE-L=0.35  IoU=0.20"
echo "  Score formula  : Score = 0.45 × SS + 0.35 × ROUGE-L + 0.20 × IoU"
echo ""

# Trial mode: use the merged 7B as the Tier-3 generator instead of 32B AWQ.
# The same 7B is still used for Tier-1 classification first, then freed before
# vLLM reloads it for generation. Use --quantization none because this merged
# checkpoint is not AWQ.
$PYTHON src/validate_system.py \
    --data            data/train_set.json \
    --model           ./models/qwen7b-parliament-merged \
    --classifier      ./models/qwen7b-parliament-merged \
    --index           data/index \
    --config          retrieval_config.json \
    --embedding-model ./models/bge-m3 \
    --device          cuda \
    --gpu-mem         0.70 \
    --max-model-len   8192 \
    --quantization    none \
    --dtype           bfloat16 \
    --temperature     0.2 \
    --top-p           0.95 \
    --rep-penalty     1.05 \
    --save-results    logs/validation_results_7b.json

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

echo ""
echo "──────────────────────────────────────────────────────────────"
echo " Job complete  : $(date)"
if [ -f "logs/validation_results_7b.json" ]; then
    SCORE=$($PYTHON -c "
import json
d = json.load(open('logs/validation_results_7b.json'))
s = d['summary']
print(f\"  SS={s['mean_ss']:.4f}  RL={s['mean_rouge_l']:.4f}  IoU={s['mean_iou']:.4f}  →  Score={s['score']:.4f}\")
")
    echo " Final result  :${SCORE}"
fi
echo " Full report   : logs/val_${SLURM_JOB_ID}.out"
echo " Per-query JSON: logs/validation_results_7b.json"
echo "──────────────────────────────────────────────────────────────"
