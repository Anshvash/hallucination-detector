# src/dataset.py
"""
Downloads HaluEval + TruthfulQA from HuggingFace,
merges them into a unified format, and saves as JSONL splits.

Run: python src/dataset.py
"""

import json
import random
import logging
from pathlib import Path
from datasets import load_dataset
import pandas as pd

from src.config import (
    DATA_RAW, DATA_PROCESSED,
    HALUEVAL_NAME, HALUEVAL_SUBSET,
    TRUTHFULQA_NAME, TRUTHFULQA_SUB,
    TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
    PROMPT_TEMPLATE
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

random.seed(RANDOM_SEED)


# ── Unified record format ──────────────────────────────────────────────────────
def make_record(prompt: str, response: str, label: str, source: str) -> dict:
    """Single unified format for all dataset records."""
    return {
        "prompt":         prompt.strip(),
        "response":       response.strip(),
        "label":          label,           # "grounded" or "hallucinated"
        "input_text":     PROMPT_TEMPLATE.format(
                              prompt=prompt.strip(),
                              response=response.strip()
                          ),
        "target_text":    label,
        "source":         source,
    }


# ── HaluEval Processing ───────────────────────────────────────────────────────
def process_halueval() -> list[dict]:
    log.info("Loading HaluEval...")
    ds = load_dataset(HALUEVAL_NAME, HALUEVAL_SUBSET)
    split = ds[list(ds.keys())[0]]
    log.info(f"HaluEval columns: {split.column_names}")
    log.info(f"HaluEval size: {len(split)}")

    records = []
    for item in split:
        # Use dialogue_history as the prompt, knowledge as context
        knowledge = item.get("knowledge", "").strip()
        dialogue  = item.get("dialogue_history", "").strip()

        # Combine knowledge + dialogue as the full prompt context
        prompt = f"{knowledge}\n\n{dialogue}".strip() if knowledge else dialogue

        hallucinated = item.get("hallucinated_response", "").strip()
        grounded     = item.get("right_response", "").strip()

        if not prompt or not hallucinated or not grounded:
            continue

        records.append(make_record(prompt, hallucinated, "hallucinated", "halueval"))
        records.append(make_record(prompt, grounded,     "grounded",     "halueval"))

    log.info(f"HaluEval: {len(records)} records ({len(records)//2} pairs)")
    return records


# ── TruthfulQA Processing ─────────────────────────────────────────────────────
def process_truthfulqa() -> list[dict]:
    """
    Load TruthfulQA generation split.
    Each item has best_answer (grounded) and incorrect_answers (hallucinated).
    We take 1 incorrect answer per question to keep balance.
    """
    log.info("Loading TruthfulQA...")
    ds = load_dataset(TRUTHFULQA_NAME, TRUTHFULQA_SUB)

    records = []
    split = ds["validation"]

    for item in split:
        question   = item.get("question", "")
        best       = item.get("best_answer", "")
        incorrect  = item.get("incorrect_answers", [])

        if not question or not best:
            continue

        # Add grounded answer
        records.append(make_record(question, best, "grounded", "truthfulqa"))

        # Add one hallucinated answer if available
        if incorrect:
            wrong = random.choice(incorrect)
            records.append(make_record(question, wrong, "hallucinated", "truthfulqa"))

    log.info(f"TruthfulQA: {len(records)} records")
    return records


# ── Split & Save ──────────────────────────────────────────────────────────────
def split_and_save(halueval_records: list, truthfulqa_records: list):
    """
    Strategy:
      - HaluEval → train + val + test
      - TruthfulQA → val + test only (independent benchmark)
    """
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # Shuffle HaluEval
    random.shuffle(halueval_records)
    n = len(halueval_records)
    train_end = int(n * TRAIN_RATIO)
    val_end   = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_records = halueval_records[:train_end]
    val_records   = halueval_records[train_end:val_end]
    test_records  = halueval_records[val_end:]

    # Split TruthfulQA 50/50 between val and test
    random.shuffle(truthfulqa_records)
    tqa_mid = len(truthfulqa_records) // 2
    val_records  += truthfulqa_records[:tqa_mid]
    test_records += truthfulqa_records[tqa_mid:]

    # Shuffle val and test after merging
    random.shuffle(val_records)
    random.shuffle(test_records)

    # Save
    splits = {
        "train": train_records,
        "val":   val_records,
        "test":  test_records,
    }

    for split_name, records in splits.items():
        path = DATA_PROCESSED / f"{split_name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Label distribution
        labels = [r["label"] for r in records]
        grounded_count    = labels.count("grounded")
        hallucinated_count = labels.count("hallucinated")
        log.info(
            f"{split_name:6s}: {len(records):6,} records | "
            f"grounded={grounded_count:,} | hallucinated={hallucinated_count:,}"
        )

    log.info(f"✅ Processed data saved to {DATA_PROCESSED}")


# ── Stats ─────────────────────────────────────────────────────────────────────
def print_stats():
    """Print a summary of the processed dataset."""
    log.info("\n" + "="*50)
    log.info("DATASET SUMMARY")
    log.info("="*50)
    for split in ["train", "val", "test"]:
        path = DATA_PROCESSED / f"{split}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            records = [json.loads(l) for l in f]
        sources = pd.Series([r["source"] for r in records]).value_counts()
        log.info(f"\n{split.upper()} ({len(records):,} records)")
        for src, count in sources.items():
            log.info(f"  {src}: {count:,}")


# ── Main ─────────────────────────────────────────────────────────────────────
def run():
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    halueval_records   = process_halueval()
    truthfulqa_records = process_truthfulqa()

    split_and_save(halueval_records, truthfulqa_records)
    print_stats()


if __name__ == "__main__":
    run()
