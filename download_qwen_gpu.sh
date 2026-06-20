#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download Qwen/Qwen2.5-32B-Instruct-AWQ on LANTA
#
# !! RUN ON THE LOGIN NODE — NOT via sbatch !!
# Compute nodes have no internet access.
#
# Run inside screen to survive SSH disconnects (~18 GB download):
#
#   screen -S qwen_download
#   bash download_qwen_gpu.sh 2>&1 | tee logs/download_qwen.log
#   # Detach: Ctrl+A then D  |  Reattach: screen -r qwen_download
#
# ---------------------------------------------------------------------------

set -euo pipefail

PROJECT_DIR="/project/zz991000-zdeva/zz991017/parliament_rag_project"

cd "${PROJECT_DIR}"
mkdir -p logs

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

module purge
module load Miniforge3/25.3.0-3

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parliament_env

echo "========================================="
echo " Node       : $(hostname)"
echo " Python     : $(python --version)"
echo " Working dir: $(pwd)"
echo " Start time : $(date)"
echo "========================================="

# ---------------------------------------------------------------------------
# Step 1 — Install hf_transfer and verify import
# ---------------------------------------------------------------------------

echo "[1/3] Installing hf_transfer …"
if python -m pip install --no-cache-dir hf_transfer \
   && python -c "import hf_transfer" 2>/dev/null; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    echo "  hf_transfer : OK — Rust parallel chunks enabled"
else
    export HF_HUB_ENABLE_HF_TRANSFER=0
    echo "  hf_transfer : unavailable — using multi-worker standard download"
fi

# ---------------------------------------------------------------------------
# Step 2 — HuggingFace environment
# ---------------------------------------------------------------------------

echo "[2/3] Configuring environment …"

export HF_HOME="${PROJECT_DIR}/models/.hf_cache"
export HF_HUB_DOWNLOAD_TIMEOUT=300

mkdir -p "${HF_HOME}"
mkdir -p "${PROJECT_DIR}/models/qwen32b_awq"

echo "  HF_HOME                   : ${HF_HOME}"
echo "  HF_HUB_ENABLE_HF_TRANSFER : ${HF_HUB_ENABLE_HF_TRANSFER}"
echo "  HF_HUB_DOWNLOAD_TIMEOUT   : ${HF_HUB_DOWNLOAD_TIMEOUT}s"
echo "  Destination               : ${PROJECT_DIR}/models/qwen32b_awq"

# ---------------------------------------------------------------------------
# Step 3 — Download via Python snapshot_download with max_workers=8
#
# snapshot_download() downloads ALL shards concurrently (8 at a time).
# huggingface-cli processes them sequentially by default — that is why
# it was slow even with hf_transfer enabled.
# ---------------------------------------------------------------------------

echo "[3/3] Downloading Qwen/Qwen2.5-32B-Instruct-AWQ with 8 parallel workers …"

python - <<'PYEOF'
import os
from huggingface_hub import snapshot_download

local_dir = os.path.join(
    "/project/zz991000-zdeva/zz991017/parliament_rag_project",
    "models/qwen32b_awq"
)

snapshot_download(
    repo_id="Qwen/Qwen2.5-32B-Instruct-AWQ",
    local_dir=local_dir,
    max_workers=8,          # 8 files downloaded in parallel
    resume_download=True,   # safe to re-run if interrupted
    ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
)

print(f"\nDone — model saved to {local_dir}")
PYEOF

echo "========================================="
echo " Download complete : $(date)"
echo " Model saved to    : ${PROJECT_DIR}/models/qwen32b_awq"
echo "========================================="
