#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download Qwen/Qwen2.5-32B-Instruct-AWQ → ./models/qwen32b_awq
#
# !! RUN ON THE LOGIN NODE — NOT via sbatch !!
# Compute nodes have no internet access.
#
# Run inside screen to survive SSH disconnects (~18 GB download):
#   screen -S qwen_download
#   bash scripts/download/download_qwen.sh 2>&1 | tee logs/download_qwen.log
#   Detach: Ctrl+A D  |  Reattach: screen -r qwen_download
# ---------------------------------------------------------------------------

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_DIR}"
mkdir -p logs

module purge
module load Miniforge3/25.3.0-3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parliament_env

echo "========================================="
echo " Node       : $(hostname)"
echo " Project    : ${PROJECT_DIR}"
echo " Start time : $(date)"
echo "========================================="

if python -m pip install --no-cache-dir hf_transfer \
   && python -c "import hf_transfer" 2>/dev/null; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    echo " hf_transfer : enabled (parallel Rust chunks)"
else
    export HF_HUB_ENABLE_HF_TRANSFER=0
    echo " hf_transfer : unavailable — using standard download"
fi

export HF_HOME="${PROJECT_DIR}/models/.hf_cache"
export HF_HUB_DOWNLOAD_TIMEOUT=300
mkdir -p "${HF_HOME}" "${PROJECT_DIR}/models/qwen32b_awq"

echo "[download] Qwen/Qwen2.5-32B-Instruct-AWQ → models/qwen32b_awq"

PROJECT_DIR="${PROJECT_DIR}" python - <<'PYEOF'
import os
from huggingface_hub import snapshot_download

local_dir = os.path.join(os.environ["PROJECT_DIR"], "models/qwen32b_awq")

snapshot_download(
    repo_id="Qwen/Qwen2.5-32B-Instruct-AWQ",
    local_dir=local_dir,
    max_workers=8,
    resume_download=True,
    ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
)

print(f"\nDone — model saved to {local_dir}")
PYEOF

echo "========================================="
echo " Done : $(date)"
echo " Path : ${PROJECT_DIR}/models/qwen32b_awq"
echo "========================================="
