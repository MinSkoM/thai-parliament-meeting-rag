# Thai Parliament RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) system for **Thai parliamentary meeting abstractive summarization**. Given a natural-language query and a meeting document, the pipeline retrieves the most relevant paragraphs and generates a concise Thai-language answer.

**Competition metric**: `Score = 0.45·SS + 0.35·ROUGE-L + 0.20·IoU`  
**Best validation score**: **0.632691** (v15, 120-query local split)

---

## Pipeline overview

```
Query + Document
        │
        ▼
┌───────────────────────────────────────┐
│ Tier 1 — Query Classification         │
│ Fine-tuned Qwen2.5-7B (transformers)  │
│ Fallback: keyword router              │
└──────────────────┬────────────────────┘
                   │ category: factual / analytical / list / overview
                   ▼
┌───────────────────────────────────────┐
│ Tier 2 — Hybrid Retrieval             │
│ BM25 (PyThaiNLP) + BGE-M3 dense       │
│ Reciprocal Rank Fusion                │
│ Optional cross-encoder reranker       │
│ Discourse-aware ref refinement        │
└──────────────────┬────────────────────┘
                   │ paragraph refs + generation context
                   ▼
┌───────────────────────────────────────┐
│ Tier 3 — 32B AWQ Generation           │
│ Qwen2.5-32B-Instruct-AWQ via vLLM    │
│ Category-tuned prompts + sanitizer    │
└──────────────────┬────────────────────┘
                   ▼
         submission / validation JSON
```

---

## Retrieval (Tier 2) details

- **BM25**: `rank_bm25.BM25Okapi` with PyThaiNLP `newmm` tokenization and Thai-digit normalization
- **Dense**: `BAAI/bge-m3` via SentenceTransformers, cosine similarity
- **Fusion**: Reciprocal Rank Fusion (`k=60`)
- **Adaptive cutoff**: score-gap elbow selection — returns 1 paragraph for single-ref queries, full contiguous block for list queries
- **Optional reranker**: `bge-reranker-v2-m3` cross-encoder with ±2 neighbor window; falls back to lexical scoring if unavailable
- **Discourse rules**: header shift, block fill, hierarchical detail expansion, near-miss correction, safe scatter collapse

## Generation (Tier 3) details

- **Model**: `Qwen2.5-32B-Instruct-AWQ` via vLLM 0.7.3 (AWQ INT4)
- **Settings**: `temperature=0.2`, `top_p=0.95`, `repetition_penalty=1.05`, `max_model_len=8192`
- **Prompting**: query-focused, Thai formal register, category-specific length controls
- **Sanitizer**: strips Chinese text tails, meta prefixes (`หมายเหตุ`, `จากบริบท`, `คำตอบคือ`, etc.)

> The 32B→7B editor cascade (v16) was tested and **rejected** — it dropped validation score from 0.633 to ~0.533. The current code uses direct 32B generation only.

---

## Validation results

| Run | Score | SS | ROUGE-L | IoU | Notes |
|---|---:|---:|---:|---:|---|
| v13 | 0.6265 | 0.8414 | 0.4433 | 0.4635 | strong retrieval baseline |
| v14 | 0.6227 | 0.8423 | 0.4312 | 0.4635 | prompt tweak hurt factual RL |
| **v15** | **0.6327** | **0.8460** | **0.4552** | **0.4635** | champion; direct 32B + sanitizer |
| v16 cascade | ~0.533 | ~0.707 | ~0.349 | 0.464 | rejected |

---

## Setup

**Prerequisites**: Python 3.10+, CUDA GPU (A100/H100 recommended), Conda

```bash
# Create environment
conda create -n parliament_env python=3.10
conda activate parliament_env

# Install dependencies
pip install -r requirements-docker.txt
```

Models must be downloaded into `./models/` before running (LANTA compute nodes are offline):

| Path | Model | Role |
|---|---|---|
| `models/qwen7b-parliament-merged` | Fine-tuned Qwen2.5-7B | Tier-1 classifier |
| `models/qwen32b_awq` | Qwen2.5-32B-Instruct-AWQ | Tier-3 generator |
| `models/bge-m3` | BAAI/bge-m3 | Retrieval + SS metric |
| `models/bge-reranker-v2-m3` | BGE Reranker v2-m3 | Optional cross-encoder |

---

## Usage

### Validation (local split, 120 queries)

```bash
# On LANTA Slurm
sbatch run_validation.sh
tail -f logs/val_<JOB_ID>.out
```

### Full inference (submission)

```bash
sbatch run_inference.sh
```

### Fine-tuning

**7B QLoRA** (Tier-1 classifier):
```bash
sbatch run_train.sh
```

**32B QLoRA** (distributed, 4 GPUs):
```bash
sbatch run_train_32b.sh

# Force a specific base model
TRAIN_BASE_MODEL=./models/Qwen2.5-32B-Instruct sbatch run_train_32b.sh
```

> Do NOT train on AWQ checkpoints (`models/qwen32b_awq`). QLoRA requires a non-quantized base.

### Docker (smoke test)

```bash
docker compose up
```

Currently runs data prep and progress callback only — not full GPU inference.

---

## Project structure

```
parliament_rag_project/
├── src/
│   ├── data_prep.py          # dataset parsing, eval split, fine-tune JSONL
│   ├── retrieval.py          # BM25+BGE-M3, RRF, discourse-aware refinement
│   ├── inference.py          # 3-tier pipeline (classifier + retrieval + generation)
│   ├── validate_system.py    # local validation: IoU, ROUGE-L, SS
│   ├── evaluate_retrieval.py # retrieval evaluation utilities
│   ├── train_qlora.py        # 7B QLoRA trainer
│   └── train_qlora_32b.py    # 30B/32B distributed QLoRA trainer
├── scripts/
│   └── mock_benchmark_lib/   # local mock of benchmark progress callback
├── run_validation.sh         # LANTA: validation job (1 GPU, 2h)
├── run_inference.sh          # LANTA: full inference job (1 GPU, 2h)
├── run_train.sh              # LANTA: 7B QLoRA job (1 GPU, 2h)
├── run_train_32b.sh          # LANTA: 32B QLoRA job (4 GPUs, 8h)
├── deepspeed_config.json     # ZeRO Stage 2 for 32B training
├── Dockerfile                # benchmark-compatible container
├── docker-compose.yml        # local smoke test
├── requirements-docker.txt   # Python dependency pins
├── ARCHITECTURE.md           # detailed architecture reference
└── data/
    └── example_test_set.json # sample input format
```

---

## Tech stack

| Component | Technology |
|---|---|
| Retrieval | BM25 (`rank-bm25`), BGE-M3 (`sentence-transformers`) |
| Reranker | BGE Reranker v2-m3 (`FlagEmbedding`) |
| Thai NLP | PyThaiNLP (`newmm` tokenizer) |
| Generation | vLLM 0.7.3, Qwen2.5-32B-Instruct-AWQ |
| Fine-tuning | PEFT (QLoRA), TRL, DeepSpeed ZeRO-2 |
| Metrics | ROUGE-L (`rouge-score`), BGE-M3 cosine SS, IoU |
| Infra | LANTA Slurm cluster (A100/H100), Docker |
