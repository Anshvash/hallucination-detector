# src/train.py
"""
Fine-tune Flan-T5 or Phi-3 with LoRA for hallucination detection.
Logs all experiments to Weights & Biases.

Run: python src/train.py
"""

import json
import logging
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np

from src.config import (
    BASE_MODEL, DATA_PROCESSED, MODEL_DIR,
    MAX_INPUT_LENGTH, MAX_TARGET_LENGTH,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES,
    BATCH_SIZE, GRAD_ACCUM_STEPS, NUM_EPOCHS, LEARNING_RATE,
    WEIGHT_DECAY, WARMUP_RATIO, FP16,
    SAVE_STEPS, EVAL_STEPS, LOGGING_STEPS,
    WANDB_PROJECT, RANDOM_SEED,
    MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES,
    RESUME_FROM_CHECKPOINT, CHECKPOINT_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)


# ── Data Loading ──────────────────────────────────────────────────────────────
def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_hf_dataset(records: list[dict]) -> Dataset:
    return Dataset.from_list([
        {"input_text": r["input_text"], "target_text": r["target_text"]}
        for r in records
    ])


# ── Tokenization ──────────────────────────────────────────────────────────────
def tokenize(batch, tokenizer):
    model_inputs = tokenizer(
        batch["input_text"],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=batch["target_text"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# ── Metrics ───────────────────────────────────────────────────────────────────
def build_compute_metrics(tokenizer):
    """Returns a compute_metrics function for the Trainer."""
    from sklearn.metrics import accuracy_score as _accuracy_score
    accuracy_metric = None

    def compute_metrics(eval_preds):
        preds, labels = eval_preds

        # Decode predictions
        if isinstance(preds, tuple):
            preds = preds[0]

        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Map text labels to int
        label_map = {"grounded": 0, "hallucinated": 1}
        pred_ids  = [label_map.get(p.strip().lower(), 0) for p in decoded_preds]
        label_ids = [label_map.get(l.strip().lower(), 0) for l in decoded_labels]

        acc = {"accuracy": _accuracy_score(label_ids, pred_ids)}

        # Hallucination recall (how many real hallucinations we catch)
        tp = sum(1 for p, l in zip(pred_ids, label_ids) if p == 1 and l == 1)
        fn = sum(1 for p, l in zip(pred_ids, label_ids) if p == 0 and l == 1)
        hallucination_recall = tp / (tp + fn + 1e-8)

        return {
            "accuracy":             round(acc["accuracy"], 4),
            "hallucination_recall": round(hallucination_recall, 4),
        }

    return compute_metrics


# ── Main Training ─────────────────────────────────────────────────────────────
def train():
    log.info(f"Loading base model: {BASE_MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model     = AutoModelForSeq2SeqLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if FP16 else torch.float32,
    )

    # ── Apply LoRA ────────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Load Data ─────────────────────────────────────────────────────────────
    log.info("Loading processed datasets...")
    train_records = load_jsonl(DATA_PROCESSED / "train.jsonl")
    val_records   = load_jsonl(DATA_PROCESSED / "val.jsonl")

    import random as _random
    _random.seed(RANDOM_SEED)

    if MAX_TRAIN_SAMPLES and len(train_records) > MAX_TRAIN_SAMPLES:
        train_records = _random.sample(train_records, MAX_TRAIN_SAMPLES)
        log.info(f"Subsampled train to {MAX_TRAIN_SAMPLES} records")
    if MAX_VAL_SAMPLES and len(val_records) > MAX_VAL_SAMPLES:
        val_records = _random.sample(val_records, MAX_VAL_SAMPLES)
        log.info(f"Subsampled val to {MAX_VAL_SAMPLES} records")

    train_ds = build_hf_dataset(train_records)
    val_ds   = build_hf_dataset(val_records)

    # Tokenize
    train_ds = train_ds.map(
        lambda b: tokenize(b, tokenizer),
        batched=True, remove_columns=train_ds.column_names
    )
    val_ds = val_ds.map(
        lambda b: tokenize(b, tokenizer),
        batched=True, remove_columns=val_ds.column_names
    )

    log.info(f"Train: {len(train_ds):,} | Val: {len(val_ds):,}")

    # ── Training Args ─────────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Compute class weights to handle imbalance
    from collections import Counter
    all_labels = [r["target_text"] for r in train_records]
    label_counts = Counter(all_labels)
    total = sum(label_counts.values())
    class_weights = {
        label: total / (len(label_counts) * count)
        for label, count in label_counts.items()
    }
    log.info(f"Class weights: {class_weights}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(MODEL_DIR / "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        fp16=FP16,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="hallucination_recall",
        greater_is_better=True,
        seed=RANDOM_SEED,
        report_to="wandb" if os.getenv("WANDB_API_KEY") else "none",
        run_name="hallucination-detector-v1",
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    from transformers import Seq2SeqTrainer as _BaseTrainer
    import torch.nn as nn

    class WeightedSeq2SeqTrainer(_BaseTrainer):
        def __init__(self, *args, label_weights=None, tok=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.label_weights = label_weights
            self.tok = tok

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.logits

            if self.label_weights and labels is not None:
                # Get token ids for grounded and hallucinated
                grounded_id     = self.tok.encode("grounded",     add_special_tokens=False)[0]
                hallucinated_id = self.tok.encode("hallucinated", add_special_tokens=False)[0]
                weight_tensor = torch.ones(logits.size(-1))
                weight_tensor[grounded_id]     = self.label_weights.get("grounded", 1.0)
                weight_tensor[hallucinated_id] = self.label_weights.get("hallucinated", 1.0)
                loss_fct = nn.CrossEntropyLoss(
                    weight=weight_tensor.to(logits.device),
                    ignore_index=-100
                )
                loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            else:
                loss = outputs.loss

            return (loss, outputs) if return_outputs else loss

    trainer = WeightedSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
        compute_metrics=build_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        label_weights=class_weights,
        tok=tokenizer,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    # Auto-detect latest checkpoint for resuming
    resume_checkpoint = None
    if RESUME_FROM_CHECKPOINT and CHECKPOINT_DIR.exists():
        checkpoints = sorted(
            [d for d in CHECKPOINT_DIR.iterdir() if d.name.startswith("checkpoint")],
            key=lambda x: int(x.name.split("-")[-1])
        )
        if checkpoints:
            resume_checkpoint = str(checkpoints[-1])
            log.info(f"✅ Resuming from checkpoint: {resume_checkpoint}")
        else:
            log.info("No checkpoint found — starting fresh training run.")
    else:
        log.info("Starting fresh training run.")

    log.info("Starting training...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # ── Save best model ───────────────────────────────────────────────────────
    best_path = MODEL_DIR / "best_model"
    trainer.save_model(str(best_path))
    tokenizer.save_pretrained(str(best_path))
    log.info(f"✅ Best model saved to {best_path}")


if __name__ == "__main__":
    train()
