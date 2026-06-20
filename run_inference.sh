#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# SLURM batch job — RAG + vLLM inference → submission.json
#
# Runs the full competition pipeline:
#   1. ParliamentHybridSearch (BM25 + BGE-M3) retrieves relevant paragraphs
#   2. Qwen2.5-32B-Instruct-AWQ (vLLM) generates abstractive summaries
#   3. Writes submission.json in the competition output format
#
# Submit with: sbatch run_inference.sh
# Monitor    : tail -f logs/inference_<JOB_ID>.log
# ---------------------------------------------------------------------------

#SBATCH --job-name=parliament-inference
#SBATCH --account=zz991017
#SBATCH --output=logs/inference_%j.log
#SBATCH --error=logs/inference_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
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

export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
export HF_HOME="${SLURM_SUBMIT_DIR}/models/.hf_cache"

# Prevent HuggingFace from attempting any network calls on the compute node
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

PYTHON=~/.conda/envs/parliament_env/bin/python

echo "========================================="
echo " Job ID      : ${SLURM_JOB_ID}"
echo " Node        : $(hostname)"
echo " GPU(s)      : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Python      : $($PYTHON --version)"
echo " Working dir : $(pwd)"
echo " Start time  : $(date)"
echo "========================================="

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

echo "[preflight] Checking required paths …"

for path in \
    "data/train_set.json" \
    "data/index/embeddings.npy" \
    "data/index/corpus.pkl" \
    "retrieval_config.json" \
    "models/qwen32b_awq/config.json" \
    "models/bge-m3/config.json"
do
    if [ ! -e "${path}" ]; then
        echo "  ERROR: missing ${path}" >&2
        exit 1
    fi
    echo "  OK : ${path}"
done

# ---------------------------------------------------------------------------
# Run inference
# ---------------------------------------------------------------------------

echo ""
echo "[inference] Starting RAG + vLLM generation …"

$PYTHON -m src.inference \
    --data          data/train_set.json \
    --model         ./models/qwen32b_gptq \
    --quantization  gptq \
    --classifier    ./models/qwen7b-parliament-merged \
    --index         data/index \
    --config        retrieval_config.json \
    --output        submission.json \
    --embedding-model ./models/bge-m3 \
    --device        cuda \
    --gpu-mem       0.80 \
    --max-model-len 8192 \
    --temperature   0.1 \
    --top-p         0.95 \
    --rep-penalty   1.1 \
    --split         all

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

echo ""
echo "========================================="
echo " Job complete  : $(date)"
if [ -f "submission.json" ]; then
    N=$(python -c "import json; d=json.load(open('submission.json')); print(len(d['results']))")
    echo " Results       : ${N} entries written to submission.json"
fi
echo "========================================="
