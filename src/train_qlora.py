"""
train_qlora.py — QLoRA fine-tuning for Qwen/Qwen2.5-7B-Instruct (non-AWQ base).

Designed for the LANTA Supercomputer (NVIDIA A100/H100 nodes).

Architecture split
------------------
  TRAINING  : Qwen2.5-7B-Instruct (non-AWQ) + BnB NF4 + LoRA → merged FP16
  INFERENCE : Qwen2.5-32B-Instruct-AWQ loaded by vLLM (no autoawq needed)

AWQ models are inference-only (integer weights, no gradients).
Fine-tuning must use the full-precision base model + BitsAndBytesConfig NF4.

Steps
-----
1. Load base model in 4-bit NF4 (BitsAndBytesConfig)
2. Attach LoRA adapters to all linear projection layers
3. Fine-tune with SFTTrainer on the ChatML-formatted dataset
4. Merge LoRA weights into the base model and save FP16 weights

Usage
-----
python -m src.train_qlora \
    --data   data/finetune_dataset.jsonl \
    --output models/qwen-parliament-qlora \
    --merged models/qwen-parliament-merged
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Training base: non-AWQ 7B — fits in 45 GB RAM with NF4, no autoawq dependency.
# The 32B-AWQ model is used exclusively by inference.py via vLLM.
_QWEN_LOCAL = "./models/Qwen2.5-7B-Instruct"
_QWEN_HF    = "Qwen/Qwen2.5-7B-Instruct"


def _valid_model_dir(path: str) -> bool:
    """Return True only if path is a directory with a config.json that has model_type."""
    cfg = os.path.join(path, "config.json")
    if not os.path.isdir(path) or not os.path.exists(cfg):
        return False
    try:
        with open(cfg, "r", encoding="utf-8") as f:
            return "model_type" in json.load(f)
    except Exception:
        return False


BASE_MODEL = _QWEN_LOCAL if _valid_model_dir(_QWEN_LOCAL) else _QWEN_HF

# LoRA target modules for Qwen architecture
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# ---------------------------------------------------------------------------
# Configuration builders
# ---------------------------------------------------------------------------

def make_bnb_config():
    """4-bit NF4 quantisation — only applied to the non-AWQ training base model."""
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def make_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig, TaskType
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,
    )


def make_training_args(output_dir: str, epochs: int, per_device_batch: int):
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=2e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        fp16=False,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="no",           # renamed from evaluation_strategy in transformers 4.45+
        dataloader_num_workers=4,
        group_by_length=True,      # pads sequences of similar length together → less padding waste
        report_to="none",
        ddp_find_unused_parameters=False,
    )


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_sft_dataset(jsonl_path: str):
    """Load ChatML JSONL and return a HuggingFace Dataset."""
    from datasets import load_dataset
    ds = load_dataset("json", data_files=jsonl_path, split="train")
    logger.info("Loaded %d training examples from %s", len(ds), jsonl_path)
    return ds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    data_path: str,
    output_dir: str,
    merged_dir: str,
    epochs: int = 3,
    per_device_batch: int = 1,
    max_seq_length: int = 4096,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    # ---- Tokenizer ----
    logger.info("Loading tokenizer for %s", BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # required for packed/batch training

    # ---- Base model (non-AWQ, loaded in 4-bit NF4 via BitsAndBytesConfig) ----
    logger.info("Loading base model %s in 4-bit NF4 …", BASE_MODEL)
    bnb_config = make_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",   # PyTorch built-in; flash_attn not required
    )
    model.config.use_cache = False   # disable KV-cache during training to save VRAM

    # ---- Prepare for k-bit training ----
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # ---- LoRA ----
    lora_config = make_lora_config(r=lora_r, alpha=lora_alpha)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- Dataset ----
    dataset = load_sft_dataset(data_path)

    def format_chat(example):
        """Apply the tokenizer's built-in chat template."""
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_chat, remove_columns=["messages"])

    # ---- Training args ----
    training_args = make_training_args(output_dir, epochs, per_device_batch)

    # ---- Trainer ----
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
    )

    logger.info("Starting QLoRA fine-tuning …")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("LoRA adapter saved to %s", output_dir)

    # ---- Merge LoRA → FP16 base weights ----
    merge_adapter(output_dir, merged_dir, tokenizer)


# ---------------------------------------------------------------------------
# Merge adapter
# ---------------------------------------------------------------------------

def merge_adapter(adapter_dir: str, merged_dir: str, tokenizer=None) -> None:
    """Merge LoRA adapter weights into the base model and save as FP16."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    logger.info("Merging LoRA adapter from %s into base model …", adapter_dir)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = peft_model.merge_and_unload()

    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    tokenizer.save_pretrained(merged_dir)

    logger.info("Merged FP16 model saved to %s", merged_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen2.5-7B Parliament")
    parser.add_argument("--data", default="data/finetune_dataset.jsonl")
    parser.add_argument("--output", default="models/qwen7b-parliament-qlora")
    parser.add_argument("--merged", default="models/qwen7b-parliament-merged")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip training and only merge an existing adapter.",
    )
    args = parser.parse_args()

    if args.merge_only:
        merge_adapter(args.output, args.merged)
    else:
        train(
            data_path=args.data,
            output_dir=args.output,
            merged_dir=args.merged,
            epochs=args.epochs,
            per_device_batch=args.batch_size,
            max_seq_length=args.max_seq_length,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )


if __name__ == "__main__":
    main()
