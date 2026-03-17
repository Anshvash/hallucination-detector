# src/evaluate.py
"""
Full evaluation suite on the test set.
Produces accuracy, per-class F1, hallucination recall,
calibration score, and a confusion matrix.

Run: python src/evaluate.py
"""

import json
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score,
    accuracy_score, brier_score_loss
)
from src.inference import detector
from src.config import DATA_PROCESSED, MODEL_DIR, LABEL2ID

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

EVAL_OUTPUT = Path("evaluation_outputs")


def load_test_set(source_filter: str = None) -> list[dict]:
    """Load test.jsonl, optionally filtering by source."""
    path = DATA_PROCESSED / "test.jsonl"
    with open(path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]
    if source_filter:
        records = [r for r in records if r["source"] == source_filter]
    return records


def evaluate_on_split(records: list[dict], split_name: str):
    """Run predictions and compute all metrics for a given split."""
    log.info(f"Evaluating on {split_name} ({len(records)} records)...")

    y_true, y_pred, y_conf = [], [], []
    label_map = {"grounded": 0, "hallucinated": 1}

    for i, record in enumerate(records):
        result = detector.predict(record["prompt"], record["response"])
        y_true.append(label_map.get(record["label"], 0))
        y_pred.append(label_map.get(result["label"], 0))
        y_conf.append(result["confidence"])

        if (i + 1) % 100 == 0:
            log.info(f"  Processed {i+1}/{len(records)}")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_conf = np.array(y_conf)

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")
    f1_per_class = f1_score(y_true, y_pred, average=None)

    # Hallucination recall (most important metric)
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    hallucination_recall = tp / (tp + fn + 1e-8)

    # Calibration (Brier score — lower is better)
    brier = brier_score_loss(y_true, y_conf)

    log.info(f"\n{'='*50}")
    log.info(f"RESULTS — {split_name}")
    log.info(f"{'='*50}")
    log.info(f"Accuracy:              {acc:.4f}")
    log.info(f"Weighted F1:           {f1:.4f}")
    log.info(f"F1 (grounded):         {f1_per_class[0]:.4f}")
    log.info(f"F1 (hallucinated):     {f1_per_class[1]:.4f}")
    log.info(f"Hallucination Recall:  {hallucination_recall:.4f}")
    log.info(f"Brier Score:           {brier:.4f} (lower=better)")
    log.info(f"\n{classification_report(y_true, y_pred, target_names=['grounded', 'hallucinated'])}")

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    EVAL_OUTPUT.mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["grounded", "hallucinated"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {split_name}")
    plt.tight_layout()
    plt.savefig(EVAL_OUTPUT / f"confusion_matrix_{split_name}.png")
    plt.close()

    return {
        "accuracy": acc,
        "f1_weighted": f1,
        "hallucination_recall": hallucination_recall,
        "brier_score": brier,
    }


def run_evaluation():
    """Evaluate on full test set + separately on each source."""
    detector.load()

    results = {}

    # Full test set
    all_records = load_test_set()
    results["full_test"] = evaluate_on_split(all_records, "full_test")

    # HaluEval only
    halueval_records = load_test_set(source_filter="halueval")
    if halueval_records:
        results["halueval"] = evaluate_on_split(halueval_records, "halueval")

    # TruthfulQA only (independent benchmark)
    tqa_records = load_test_set(source_filter="truthfulqa")
    if tqa_records:
        results["truthfulqa"] = evaluate_on_split(tqa_records, "truthfulqa")

    # Save results summary
    summary_path = EVAL_OUTPUT / "results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\n✅ Evaluation complete. Results saved to {EVAL_OUTPUT}/")

    return results


if __name__ == "__main__":
    run_evaluation()
