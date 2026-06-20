FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/models/.hf_cache \
    TRANSFORMERS_CACHE=/app/models/.hf_cache \
    HF_DATASETS_CACHE=/app/models/.hf_cache/datasets \
    TOKENIZERS_PARALLELISM=false \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    BENCHMARK_INPUT_ROOT=/model/test \
    BENCHMARK_OUTPUT_ROOT=/result \
    BENCHMARK_PROGRESS_BIN=/benchmark_lib/progress \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt \
    && pip uninstall -y torchvision torchaudio || true

COPY src ./src

COPY scripts/mock_benchmark_lib/progress /benchmark_lib/progress

RUN chmod +x /benchmark_lib/progress \
    && mkdir -p /app/models /app/logs /model/test /result /tmp/parliament_index

CMD ["python", "-m", "src.benchmark_entrypoint"]
