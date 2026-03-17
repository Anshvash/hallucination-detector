# src/inference.py
"""
Load the fine-tuned model and run predictions.
Used by both the API and the Gradio demo.
"""

import logging
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

from src.config import (
    BASE_MODEL, MODEL_DIR,
    MAX_INPUT_LENGTH, MAX_TARGET_LENGTH,
    HALLUCINATION_THRESHOLD, PROMPT_TEMPLATE
)

log = logging.getLogger(__name__)


class HallucinationDetector:
    """Singleton inference wrapper. Load once, predict many."""

    def __init__(self):
        self.model     = None
        self.tokenizer = None
        self.device    = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self, model_path: Path = None):
        path = str(model_path or MODEL_DIR / "best_model")
        log.info(f"Loading model from {path} on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

        # Try loading as PEFT model, fall back to standard if not PEFT
        try:
            self.model = PeftModel.from_pretrained(base, path)
            log.info("Loaded as PEFT/LoRA model.")
        except Exception:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(path)
            log.info("Loaded as standard model.")

        self.model.to(self.device)
        self.model.eval()
        log.info("✅ Model ready.")

    def predict(self, prompt: str, response: str) -> dict:
        """
        Predict whether a response is hallucinated or grounded.

        Returns:
            label:       "hallucinated" or "grounded"
            confidence:  float 0.0–1.0
            explanation: human-readable string
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call .load() first.")

        input_text = PROMPT_TEMPLATE.format(
            prompt=prompt.strip(),
            response=response.strip()
        )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_TARGET_LENGTH,
                output_scores=True,
                return_dict_in_generate=True,
            )

        # Decode predicted label
        predicted_text = self.tokenizer.decode(
            outputs.sequences[0], skip_special_tokens=True
        ).strip().lower()

        # Map to label
        label = "hallucinated" if "hallucinated" in predicted_text else "grounded"

        # Confidence from generation scores
        confidence = self._get_confidence(outputs)

        explanation = (
            f"The response appears to contain false or unsupported information."
            if label == "hallucinated"
            else f"The response appears to be factually grounded."
        )

        return {
            "label":       label,
            "confidence":  round(confidence, 4),
            "explanation": explanation,
            "raw_output":  predicted_text,
        }

    def predict_batch(self, items: list[dict]) -> list[dict]:
        """Predict for a list of {prompt, response} dicts."""
        return [self.predict(item["prompt"], item["response"]) for item in items]

    def _get_confidence(self, outputs) -> float:
        """Extract confidence from generation scores."""
        try:
            scores = outputs.scores
            if scores:
                probs = torch.softmax(scores[0][0], dim=-1)
                return float(probs.max().item())
        except Exception:
            pass
        return 0.5

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# Global singleton
detector = HallucinationDetector()
