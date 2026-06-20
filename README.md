# Thai Parliament Meeting RAG

A Retrieval-Augmented Generation pipeline for **abstractive question answering over Thai parliamentary meeting transcripts**.

Given a natural-language query and a meeting document, the system retrieves the most relevant paragraphs and generates a concise formal Thai answer using a 32B LLM.

**Competition metric** — `Score = 0.45·SS + 0.35·ROUGE-L + 0.20·IoU`  
**Best score** — `0.6327` (v15, 120-query validation split)

---

## How it works

```
Query + Document ID
        │
        ▼
┌─────────────────────────────────────────┐
│  Tier 1 · Query Classification          │
│  Qwen2.5-7B fine-tuned on parliament    │
│  Fallback: keyword router               │
│  → factual / analytical / list /        │
│    overview                             │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Tier 2 · Hybrid Retrieval              │
│  BM25 (PyThaiNLP) + BGE-M3 dense        │
│  Reciprocal Rank Fusion (k=60)          │
│  Optional BGE cross-encoder reranker    │
│  Discourse-aware ref refinement         │
│  → paragraph refs + generation context  │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Tier 3 · Generation                    │
│  Qwen2.5-32B-Instruct-AWQ via vLLM      │
│  Category-specific prompts + sanitizer  │
│  → final answer                         │
└─────────────────────────────────────────┘
```

---

## Validation history

| Run | Score | SS | ROUGE-L | IoU | Notes |
|---|---:|---:|---:|---:|---|
| v13 | 0.6265 | 0.8414 | 0.4433 | 0.4635 | retrieval baseline |
| v14 | 0.6227 | 0.8423 | 0.4312 | 0.4635 | prompt tweak hurt factual RL |
| **v15** | **0.6327** | **0.8460** | **0.4552** | **0.4635** | champion |
| v16 cascade | ~0.533 | ~0.707 | ~0.349 | 0.464 | rejected — 7B editor damaged answers |

---

## Project structure

```
├── src/
│   ├── retrieval.py            BM25 + BGE-M3 + RRF + discourse refinement
│   ├── inference.py            3-tier production pipeline
│   ├── data_prep.py            dataset parsing, splits, fine-tune JSONL
│   ├── validate_system.py      local validation (IoU, ROUGE-L, SS)
│   ├── evaluate_retrieval.py   retrieval evaluation utilities
│   ├── train_qlora.py          7B QLoRA trainer (Tier-1 classifier)
│   ├── train_qlora_32b.py      32B distributed QLoRA trainer
│   └── benchmark_entrypoint.py Docker benchmark entry point
│
├── scripts/
│   ├── slurm/
│   │   ├── run_validation.sh   LANTA validation job  (1 GPU · 2h)
│   │   └── run_inference.sh    LANTA inference job   (1 GPU · 2h)
│   ├── download/
│   │   ├── download_qwen.sh    Download Qwen2.5-32B-AWQ (~18 GB)
│   │   └── download_reranker.sh Download BGE reranker (~2.3 GB)
│   ├── analysis/
│   │   ├── analyze_errors.py   Per-query error breakdown
│   │   └── audit_train.py      Audit predictions against train set
│   └── mock_benchmark_lib/
│       └── progress            Local mock of benchmark progress callback
│
├── Dockerfile                  Dev / smoke-test image
├── Dockerfile.submit           Self-contained competition submission image
├── docker-compose.yml          Local smoke-test runner
├── requirements.txt            Python dependency pins
└── ARCHITECTURE.md             Detailed architecture & decision log
```

---

## Setup

**Prerequisites:** Python 3.10+, Conda, CUDA GPU (A100/H100 recommended for 32B)

```bash
conda create -n parliament_env python=3.10
conda activate parliament_env
pip install -r requirements.txt
```

### Download models

Run on the **login node** (not via sbatch — compute nodes have no internet):

```bash
# Qwen2.5-32B-Instruct-AWQ  (~18 GB)
bash scripts/download/download_qwen.sh

# BGE reranker  (~2.3 GB, optional but improves retrieval)
bash scripts/download/download_reranker.sh
```

Expected layout under `models/`:

```
models/
├── qwen32b_awq/              Tier-3 generator  (AWQ INT4)
├── qwen7b-parliament-merged/ Tier-1 classifier (fine-tuned)
├── bge-m3/                   Retrieval + SS metric
└── bge-reranker-v2-m3/       Optional cross-encoder reranker
```

---

## Running on LANTA (Slurm)

```bash
# Validate on 120-query local split
sbatch scripts/slurm/run_validation.sh
tail -f logs/val_<JOB_ID>.out

# Full inference → submission.json
sbatch scripts/slurm/run_inference.sh
tail -f logs/inference_<JOB_ID>.log
```

---

## Fine-tuning

**7B QLoRA** — trains the Tier-1 query classifier:
```bash
sbatch run_train.sh
```

**32B QLoRA** — injects Thai parliament compression style into the generator:
```bash
sbatch run_train_32b.sh

# Force a specific base model
TRAIN_BASE_MODEL=./models/Qwen2.5-32B-Instruct sbatch run_train_32b.sh
```

> Do **not** train on AWQ checkpoints. QLoRA requires a non-quantized base model.

---

## Docker

```bash
# Smoke test (data prep + progress callback only, no GPU required)
docker compose up

# Build the full self-contained submission image (~43 GB, GPU required)
docker build -f Dockerfile.submit -t parliament-submit .
```

---

## Tech stack

| Layer | Technology |
|---|---|
| Retrieval | `rank-bm25`, `BAAI/bge-m3` (SentenceTransformers) |
| Reranker | `BAAI/bge-reranker-v2-m3` (FlagEmbedding) |
| Thai NLP | PyThaiNLP `newmm` tokenizer |
| Generation | vLLM 0.7.3 · Qwen2.5-32B-Instruct-AWQ |
| Fine-tuning | PEFT (QLoRA) · TRL · DeepSpeed ZeRO-2 |
| Metrics | ROUGE-L · BGE-M3 cosine SS · Paragraph IoU |
| Infra | LANTA Slurm (A100/H100) · Docker |

See [ARCHITECTURE.md](ARCHITECTURE.md) for full design decisions, retrieval rules, and known risks.
