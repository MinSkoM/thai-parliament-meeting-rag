#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Download BAAI/bge-reranker-v2-m3 → ./models/bge-reranker-v2-m3
# (Tier-2 cross-encoder reranker; ~2.3 GB. Multilingual incl. Thai.)
#
# !! RUN ON THE LOGIN NODE — NOT via sbatch (compute nodes have no internet) !!
#   bash scripts/download/download_reranker.sh
# ---------------------------------------------------------------------------
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST_DIR="${PROJECT_DIR}/models/bge-reranker-v2-m3"

cd "${PROJECT_DIR}"
mkdir -p logs

module purge
module load Miniforge3/25.3.0-3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parliament_env

echo "========================================="
echo " Node       : $(hostname)"
echo " Model      : BAAI/bge-reranker-v2-m3"
echo " Destination: ${DEST_DIR}"
echo " Start time : $(date)"
echo "========================================="

# hf_transfer if available
if python -c "import hf_transfer" 2>/dev/null; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
else
    export HF_HUB_ENABLE_HF_TRANSFER=0
fi
export HF_HOME="${PROJECT_DIR}/models/.hf_cache"
mkdir -p "${HF_HOME}" "${DEST_DIR}"

DEST_DIR="${DEST_DIR}" python - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="BAAI/bge-reranker-v2-m3",
    local_dir=os.environ["DEST_DIR"],
    max_workers=8,
    resume_download=True,
    # safetensors only; skip pytorch_model.bin + ONNX to save space
    ignore_patterns=["*.bin", "onnx/*", "*.onnx", "*.h5", "*.msgpack"],
)
print(f"\nDone → {os.environ['DEST_DIR']}")
PYEOF

# sanity: config.json with model_type must exist (else _valid_model_dir → reranker stays off)
python -c "import json,sys; c=json.load(open('${DEST_DIR}/config.json')); print('model_type:', c.get('model_type')); sys.exit(0 if 'model_type' in c else 1)" \
  && echo "  ✓ reranker dir valid — _get_reranker() will load it" \
  || { echo "  ✗ config.json invalid — reranker will stay disabled" >&2; exit 1; }

echo "========================================="
echo " Reranker ready. Verify it actually loads:"
echo "   python -c \"from FlagEmbedding import FlagReranker; r=FlagReranker('${DEST_DIR}', use_fp16=True); print(r.compute_score([['ทดสอบ','ทดสอบ']], normalize=True))\""
echo " Done : $(date)"
echo "========================================="
