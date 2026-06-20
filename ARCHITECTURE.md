# Thai Parliament RAG Pipeline — Current Architecture

**Project**: Thai Parliament Meeting Abstractive Summarization  
**Infrastructure**: LANTA Slurm cluster, NVIDIA A100/H100 class GPUs  
**Primary metric**: `Score = 0.45·SS + 0.35·ROUGE-L + 0.20·IoU`  
**Current champion**: **v15 validation score 0.632691** with 32B AWQ generation, v15 sanitizer, and no 7B editor cascade  
**Current code posture**: retrieval is strong and intentionally conservative; generation uses direct 32B AWQ, not the failed 32B→7B cascade experiment

---

## Critical Operating Notes

1. **Do not re-enable the 32B reasoner → 7B editor cascade by default.** The v16 cascade test collapsed validation score to about `0.5330` because the editor over-compressed / style-shifted answers. The code has been rolled back to the v15 direct-32B path.
2. **Do not train on AWQ checkpoints.** `./models/qwen32b_awq` is inference-only. QLoRA must use a non-AWQ base such as `./models/typhoon2.5-qwen3-30b-a3b` or `./models/Qwen2.5-32B-Instruct`.
3. **All new retrieval heuristics must be justified against the full `train_set.json`, not only the 120-query validation split.** This rule exists to prevent private leaderboard collapse.
4. **LANTA compute nodes are offline.** Scripts set `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `HF_HUB_OFFLINE=1`; models must already exist under `./models`.

---

## Table of Contents

1. [Validation Status](#1-validation-status)
2. [Dataset and Data Flow](#2-dataset-and-data-flow)
3. [Runtime Architecture](#3-runtime-architecture)
4. [Tier 1 — Query Classification](#4-tier-1--query-classification)
5. [Tier 2 — Discourse-Aware Retrieval](#5-tier-2--discourse-aware-retrieval)
6. [Tier 3 — 32B AWQ Generation](#6-tier-3--32b-awq-generation)
7. [Validation Harness](#7-validation-harness)
8. [Fine-Tuning Paths](#8-fine-tuning-paths)
9. [LANTA Slurm Operations](#9-lanta-slurm-operations)
10. [Docker / Benchmark Harness](#10-docker--benchmark-harness)
11. [Model Registry](#11-model-registry)
12. [Environment](#12-environment)
13. [File Manifest](#13-file-manifest)
14. [Known Risks and Next Steps](#14-known-risks-and-next-steps)

---

## 1. Validation Status

### Champion run: v15

`logs/validation_results_v15.json` is the current best local validation run.

| Metric | Value |
|---|---:|
| Queries | 120 |
| Mean SS | 0.845982 |
| Mean ROUGE-L | 0.455167 |
| Mean IoU | 0.463455 |
| Overall score | **0.632691** |

Per category:

| Category | n | SS | ROUGE-L | IoU |
|---|---:|---:|---:|---:|
| analytical | 95 | 0.843689 | 0.403484 | 0.459113 |
| list | 8 | 0.846247 | 0.610307 | 0.812500 |
| factual | 17 | 0.858673 | 0.670976 | 0.323466 |

### Recent generation experiments

| Run | Score | Mean SS | Mean RL | Mean IoU | Result |
|---|---:|---:|---:|---:|---|
| v13 | 0.626458 | 0.841360 | 0.443300 | 0.463455 | strong retrieval baseline |
| v14 | 0.622662 | 0.842331 | 0.431205 | 0.463455 | prompt tweak hurt factual RL |
| **v15** | **0.632691** | **0.845982** | **0.455167** | **0.463455** | champion; direct 32B + sanitizer |
| v16 cascade attempt | ~0.5330 | ~0.7072 | ~0.3488 | 0.4635 | rejected; 7B editor damaged answers |

### Interpretation

- Retrieval IoU is stable at `0.463455`; the remaining score pressure is mostly generation quality, especially analytical ROUGE-L.
- List IoU is very strong at `0.8125`, confirming hierarchy/list extraction is working.
- The direct 32B generator plus sanitizer is currently safer than multi-model editor cascades.

---

## 2. Dataset and Data Flow

### Dataset shape

`data/train_set.json` has top-level `docs` and `queries` arrays. Queries are not nested in documents.

```json
{
  "docs": [
    {"doc_id": "...", "paragraphs": [{"para_id": "P1", "text": "..."}]}
  ],
  "queries": [
    {"ID": "Q0001", "doc_id": "...", "query": "...", "refs": ["P5"], "abstractive": "..."}
  ]
}
```

Known dataset scale from the project data:

| Property | Value |
|---|---:|
| Documents | 50 |
| Paragraphs | 8,393 |
| Queries | 1,239 |
| Validation split | 120 queries, document-stratified |
| Fine-tune JSONL | `data/finetune_dataset.jsonl` |

### Data preparation

`src/data_prep.py` owns all dataset transformations:

- `build_search_corpus()` creates paragraph-level retrieval corpus records.
- `build_eval_set()` creates inference/evaluation query records.
- `train_val_split()` creates the local document-stratified validation split.
- `build_fine_tune_dataset()` creates ChatML SFT examples from retrieved gold refs and abstractive answers.

The fine-tune JSONL format is ChatML-style messages:

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "context + query ..."},
    {"role": "assistant", "content": "ground-truth abstractive answer"}
  ]
}
```

---

## 3. Runtime Architecture

```text
                ┌─────────────────────────────────────────┐
                │ data/train_set.json or benchmark input   │
                └────────────────────┬────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────┐
│ Tier 1: Query classification                                        │
│ Qwen2.5-7B Parliament merged model, transformers bf16               │
│ fallback: keyword_classify()                                        │
└───────────────────────────────────┬────────────────────────────────┘
                                    │ category
                                    ▼
┌────────────────────────────────────────────────────────────────────┐
│ Tier 2: Hybrid retrieval + annotator-like refinement                │
│ BM25 + BGE-M3 dense + RRF + optional neighbor reranking             │
│ discourse-aware ref refinement + safe scatter collapse              │
└───────────────────────────────────┬────────────────────────────────┘
                                    │ precise refs + padded gen context
                                    ▼
┌────────────────────────────────────────────────────────────────────┐
│ Tier 3: 32B AWQ generation                                          │
│ Qwen2.5-32B-Instruct-AWQ via vLLM, direct answer generation          │
│ prompt constraints + regex sanitizer                                │
└───────────────────────────────────┬────────────────────────────────┘
                                    ▼
                     submission / validation JSON
```

Important runtime invariant:

- The 7B classifier is loaded, used, and freed before vLLM loads the 32B AWQ generator.
- Generation context padding is prompt-only; submitted IoU refs remain the refined precise refs.

---

## 4. Tier 1 — Query Classification

**File**: `src/inference.py`  
**Class**: `ParliamentInferencePipeline.classify_queries()`  
**Model path**: `./models/qwen7b-parliament-merged`, fallback to keyword router if absent

### Categories

`CATEGORIES = ["overview", "analytical", "list", "factual"]`

`CATEGORY_CONFIG` in `src/inference.py`:

| Category | top_k ceiling | max_new_tokens | Current rationale |
|---|---:|---:|---|
| factual | 2 | 150 | precision-bound, many single-ref questions |
| analytical | 3 | 350 | v15 restored broader context after k=2 hurt RL/SS |
| list | 5 | 450 | matches list block size without v8-style over-retrieval |
| overview | 2 | 600 | rare, concise high-level responses |

### Keyword fallback

`keyword_classify()` routes in this order:

1. overview
2. list
3. analytical
4. factual

List is intentionally checked before analytical so enumerable “อย่างไร/ใดบ้าง” questions do not collapse into analytical.

---

## 5. Tier 2 — Discourse-Aware Retrieval

**File**: `src/retrieval.py`  
**Core class**: `ParliamentHybridSearch`

### Base retrieval

1. Scope to a single `doc_id`.
2. Score paragraphs with BM25 using PyThaiNLP tokenization and Thai-digit normalization.
3. Score paragraphs with BGE-M3 dense embeddings.
4. Fuse with Reciprocal Rank Fusion.
5. Optionally rerank top hits and their neighbors.
6. Select refs with fixed top-k or adaptive cutoff.
7. Refine refs with annotator-derived discourse logic.

### Optional reranker / neighbor reranking

`_rerank_with_neighbors()` builds a candidate pool around top-ranked hits with `±2` paragraph neighbors.

- If local `./models/bge-reranker-v2-m3` exists and `FlagEmbedding` can load it, cross-encoder scores are used.
- Otherwise it falls back to lexical/answer-cue scoring.
- Guardrails skip Tier-2 neighbor reranking for broad block queries and already-contiguous high-confidence blocks, preventing list/block damage.

### Annotator intent model

`infer_annotator_intent()` maps queries into:

- `list_high_level`
- `list_detail`
- `analytical`
- `factual`
- `speaker_specific`

This is separate from Tier-1 generation categories. It controls ref expansion and filtering, not answer style.

### Boundary and noise rules

Implemented signals include:

- hard boundaries: `ระเบียบวาระที่`, `เรื่องอื่น ๆ`, `มติที่ประชุม`, `ที่ประชุมมีมติ`, `เมื่อประชุมเป็นเวลาพอสมควรแล้ว`
- acknowledgement noise: `ที่ประชุมรับทราบ`
- roster-line detection
- speaker-turn detection
- agenda/header placeholders
- parent/child numbering levels
- broad block query guards such as `ครอบคลุม ... มิติ`, `ยกตัวอย่าง`, `แนวทาง ... อย่างไรบ้าง`

### Ref refinement path

`refine_refs()` applies post-RRF rules that affect IoU refs:

1. **Header shift**: if a selected paragraph is a header/agenda placeholder, shift to the next substantive paragraph unless the query asks for the header itself.
2. **Block fill**: for list/detail queries, fill small gaps between retrieved refs to capture a contiguous enumerated block.
3. **Hierarchical detail block**: for `แต่ละด้าน/แต่ละมาตรการ/แต่ละแนวทาง` questions, keep the detected introduced block and drop background.
4. **Near-miss correction**: `_refine_near_miss_refs()` shifts/augments adjacent paragraphs when the selected paragraph is a discourse neighbor of the true answer.
5. **Safe scatter collapse**: `_safe_scatter_collapse()` collapses far-scattered over-retrieval only for precision-type questions and preserves valid multi-ref/list exceptions.

### Annotator override

For specific broad structural query types, `expand_like_annotator()` can override raw retrieval with discourse-aware extraction:

- same-level sibling collection for high-level lists
- detail block extraction for list-detail queries
- speaker turn stitching for speaker-specific queries
- minimal fact/reason extraction for factual/analytical queries

### Generation-only padding

`expand_context()` adds sequential neighbors only to the generation prompt. It never changes submitted `refs`.

`annotator_generation_window()` increases generation context to `window=2` for exact-rate parent queries so the answer-value child paragraph can be seen while IoU refs stay tight.

---

## 6. Tier 3 — 32B AWQ Generation

**File**: `src/inference.py`  
**Model**: `./models/qwen32b_awq`  
**Loader**: vLLM 0.7.3

`_ensure_llm()` initializes:

```python
LLM(
    model=self.model_path,
    quantization="awq",
    dtype="float16",
    tensor_parallel_size=1,
    gpu_memory_utilization=self.gpu_memory_utilization,
    max_model_len=self.max_model_len,
    trust_remote_code=True,
    enforce_eager=True,
)
```

Default validation settings:

- `--gpu-mem 0.80`
- `--max-model-len 8192`
- `temperature=0.2`
- `top_p=0.95`
- `repetition_penalty=1.05`

### Prompting

The v15 champion path uses direct 32B generation with:

- query-focused structural echoing
- answer only from provided context
- no citations / markdown / meta commentary
- concise formal Thai register
- category-specific answer length controls
- analytical prompt guard: 1–2 sentences, direct conclusion first, no filler openers

### Sanitizer

`clean_generated_answer()` removes common output leakage:

- Chinese text tail cut
- meta prefixes such as `หมายเหตุ`, `Note`, `จากบริบท`, `จากเอกสารอ้างอิง`, `จากข้อมูลที่ให้มา`, `คำตอบคือ`
- meta lines containing `请注意`, `ideal`, `actual answer`, `from the context`
- Chinese punctuation normalization

### Rejected cascade

The attempted two-stage cascade:

```text
32B extraction → release vLLM → 7B SFT/LoRA editor compression
```

was tested and rejected after validation score dropped to ~`0.5330`. The current code no longer contains `--editor`, `ENABLE_7B_EDITOR_CASCADE`, or editor-loading logic.

---

## 7. Validation Harness

**File**: `src/validate_system.py`

The harness:

1. Loads the document-stratified validation split.
2. Runs the full pipeline.
3. Computes IoU, ROUGE-L, and SS.
4. Emits `logs/validation_results.json`.

Metric details:

- IoU compares submitted paragraph IDs against gold `refs`.
- ROUGE-L uses PyThaiNLP tokenization and Thai-digit normalization.
- SS uses BGE-M3 cosine similarity via the already-loaded searcher encoder.

Run on LANTA:

```bash
sbatch run_validation.sh
tail -f logs/val_<JOB_ID>.out
```

---

## 8. Fine-Tuning Paths

### 8.1 Existing 7B QLoRA path

**File**: `src/train_qlora.py`  
**Launcher**: `run_train.sh`

Purpose:

- Fine-tune `Qwen2.5-7B-Instruct` non-AWQ with NF4 QLoRA.
- Merge adapter into `./models/qwen7b-parliament-merged`.
- Current runtime uses this merged model as Tier-1 classifier.

Key settings:

- `r=16`, `alpha=32`
- target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- `paged_adamw_8bit`
- `gradient_checkpointing=True`
- `attn_implementation="sdpa"`

### 8.2 New 30B/32B QLoRA path

**File**: `src/train_qlora_32b.py`  
**Launcher**: `run_train_32b.sh`  
**DeepSpeed config**: `deepspeed_config.json`

Purpose:

- Inject Thai Parliament “extreme abstractive compression” style into a non-AWQ 30B/32B base.
- Train adapters only; merging is optional and disabled by default.

Supported base models:

- `./models/typhoon2.5-qwen3-30b-a3b`
- `./models/Qwen2.5-32B-Instruct`
- remote fallback IDs exist in code, but LANTA compute nodes should use local models only.

Mandatory safety:

- The script rejects model paths containing `awq`.
- It uses `DataCollatorForCompletionOnlyLM` with response template `<|im_start|>assistant\n`, so loss is computed only on ground-truth answer tokens, not the context/query block.

32B QLoRA defaults:

| Setting | Value |
|---|---:|
| quantization | BitsAndBytes 4-bit NF4 |
| double quantization | enabled |
| compute dtype | `torch.bfloat16` |
| LoRA rank | 64 |
| LoRA alpha | 128 |
| LoRA dropout | 0.05 |
| max sequence length | 4096 |
| learning rate | `2e-5` |
| scheduler | cosine |
| warmup ratio | 0.05 |
| per-device train batch | 1 |
| grad accumulation | 8 |
| default GPUs | 4 |
| effective batch | 32 |

Run on LANTA:

```bash
sbatch run_train_32b.sh
tail -f logs/train32b_<JOB_ID>.log
```

Force Qwen 32B base:

```bash
TRAIN_BASE_MODEL=./models/Qwen2.5-32B-Instruct sbatch run_train_32b.sh
```

### DeepSpeed

`deepspeed_config.json` currently uses ZeRO Stage 2 with CPU optimizer offload and activation checkpointing. This is the default because QLoRA + ZeRO-3 can be more brittle with quantized modules.

---

## 9. LANTA Slurm Operations

| Script | GPUs | CPUs | RAM | Time | Purpose |
|---|---:|---:|---:|---:|---|
| `run_validation.sh` | 1 | 16 | 60G | 2h | validation split → `logs/validation_results.json` |
| `run_inference.sh` | 1 | 16 | 60G | 2h | full inference → `submission.json` |
| `run_train.sh` | 1 | 16 | 45G | 2h | 7B QLoRA training path |
| `run_train_32b.sh` | 4 | 32 | 220G | 8h | 30B/32B distributed QLoRA SFT |

Common Slurm environment:

- `cd ${SLURM_SUBMIT_DIR}`
- `module load Miniforge3/25.3.0-3`
- `conda activate parliament_env`
- `PYTHONPATH=${SLURM_SUBMIT_DIR}`
- `HF_HOME=${SLURM_SUBMIT_DIR}/models/.hf_cache`
- offline HF flags
- `TOKENIZERS_PARALLELISM=false`

### Current validation command

```bash
cd /project/zz991000-zdeva/zz991017/parliament_rag_project
sbatch run_validation.sh
```

### Current inference command

```bash
cd /project/zz991000-zdeva/zz991017/parliament_rag_project
sbatch run_inference.sh
```

---

## 10. Docker / Benchmark Harness

**Files**: `Dockerfile`, `docker-compose.yml`, `scripts/mock_benchmark_lib/progress`

The Docker setup is intentionally minimal and aligned with the CheeseCake-style benchmark path convention:

| Container path | Host mount | Purpose |
|---|---|---|
| `/model/test` | `./data` | input dataset |
| `/result` | `./output` | output artifacts |
| `/benchmark_lib` | `./scripts/mock_benchmark_lib` | mock progress binary |
| `/app/models` | `./models` | local model cache |
| `/app/logs` | `./logs` | logs |

Current container command:

```bash
/benchmark_lib/progress 0 && \
python -m src.data_prep --data /model/test/train_set.json --output /result/finetune_dataset.jsonl && \
/benchmark_lib/progress 100
```

This Docker path is currently a runnable/progress smoke test, not the full GPU inference submission path.

---

## 11. Model Registry

| Model | Role | Path | Quantization | Loader |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 7B training base | `./models/Qwen2.5-7B-Instruct` | NF4 at training runtime | transformers |
| qwen7b-parliament-merged | Tier-1 classifier | `./models/qwen7b-parliament-merged` | FP16/bf16 | transformers |
| Qwen2.5-32B-Instruct-AWQ | Tier-3 generator | `./models/qwen32b_awq` | AWQ INT4 | vLLM |
| BAAI/bge-m3 | retrieval + SS | `./models/bge-m3` | normal local HF model | SentenceTransformers |
| bge-reranker-v2-m3 | optional neighbor reranker | `./models/bge-reranker-v2-m3` | optional | FlagEmbedding |
| Typhoon/Qwen 30B/32B non-AWQ | 32B QLoRA base | `./models/typhoon2.5-qwen3-30b-a3b` or `./models/Qwen2.5-32B-Instruct` | NF4 at training runtime | transformers + PEFT |

---

## 12. Environment

Core requirements are in `requirements.txt`:

- `vllm==0.7.3`
- `transformers>=4.49,<5`
- `compressed-tensors==0.9.1`
- `numpy==1.26.4`
- `scikit-learn==1.6.1`
- `datasets`
- `rank-bm25`
- `pythainlp>=5.0.4`
- `sentence-transformers>=3.0.1`
- `peft>=0.12.0`
- `accelerate>=0.34.2`
- `trl>=0.10.0`
- `bitsandbytes>=0.43.3`
- `deepspeed>=0.14.5`
- `rouge-score==0.1.2`

Deliberately excluded:

- `autoawq` — incompatible with the current transformers stack and unnecessary because vLLM serves AWQ natively.

---

## 13. File Manifest

| File | Purpose |
|---|---|
| `src/data_prep.py` | dataset parsing, eval split, fine-tune JSONL creation |
| `src/retrieval.py` | BM25+BGE-M3 retrieval, reranking, discourse-aware ref refinement |
| `src/evaluate_retrieval.py` | retrieval/index evaluation utilities |
| `src/inference.py` | 3-tier production inference pipeline |
| `src/validate_system.py` | local validation metrics and JSON report |
| `src/train_qlora.py` | existing 7B QLoRA trainer |
| `src/train_qlora_32b.py` | new distributed 30B/32B QLoRA trainer |
| `src/quantize_awq.py` | AWQ quantization utility placeholder/path |
| `run_validation.sh` | LANTA validation job |
| `run_inference.sh` | LANTA full inference job |
| `run_train.sh` | LANTA 7B QLoRA job |
| `run_train_32b.sh` | LANTA 30B/32B QLoRA job |
| `deepspeed_config.json` | ZeRO-2 config for 32B QLoRA |
| `Dockerfile` | minimal benchmark-compatible container |
| `docker-compose.yml` | local container smoke test with CheeseCake-style paths |
| `scripts/mock_benchmark_lib/progress` | local mock of benchmark progress callback |
| `requirements.txt` | Python dependency pins |
| `download_qwen_gpu.sh` | model download helper |
| `logs/validation_results_v*.json` | validation run artifacts |

---

## 14. Known Risks and Next Steps

### Highest-risk items

1. **Private leaderboard overfitting**: validation rules are useful but can overfit 120 local queries. Retrieval changes must be checked against the full 1,239-query training distribution before code changes.
2. **Generation bottleneck**: analytical ROUGE-L remains the largest score ceiling. v16 cascade failed, so future attempts should prefer data/model training or very small sanitizer changes over aggressive runtime editor rewrites.
3. **32B QLoRA base availability**: LANTA must have a complete non-AWQ base model. Corrupt `.safetensors` shards will fail during loading.
4. **Optional reranker dependency**: `FlagEmbedding` and `./models/bge-reranker-v2-m3` are optional. If absent, retrieval falls back to lexical neighbor reranking.
5. **Docker is not yet full GPU inference**: it currently proves path/progress mechanics and data prep only.

### Recommended next steps

1. Run v15 validation after every substantial code change and compare against `logs/validation_results_v15.json`.
2. If training 32B QLoRA, first run a short smoke training with `--max-steps 5` before a full 3-epoch job.
3. Evaluate the trained 32B adapter offline on the validation split before any platform submission.
4. Preserve the v15 direct-32B inference path as the rollback baseline.
