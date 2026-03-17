# 🧠 LLM Hallucination Detector

> A fine-tuned model that detects whether an LLM's response is **grounded**, **hallucinated**, or **partially hallucinated** — without needing a reference document.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-PEFT%20%2B%20LoRA-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green)
![Gradio](https://img.shields.io/badge/Gradio-Demo-yellow)

---

## 🎯 What This Project Does

Most hallucination detection tools require a reference document to compare against.
This project fine-tunes a small LLM (Phi-3-mini / Flan-T5) to detect hallucinations
**intrinsically** — just from the prompt-response pair itself.

**Input:**
```
Prompt:   "What year did Einstein win the Nobel Prize?"
Response: "Einstein won the Nobel Prize in 1923 for his work on relativity."
```

**Output:**
```json
{
  "label": "hallucinated",
  "confidence": 0.94,
  "explanation": "Einstein won in 1921 for the photoelectric effect, not 1923 for relativity."
}
```

---

## 🏗️ Architecture

```
HaluEval + TruthfulQA Datasets
          │
          ▼
  Data Processing Pipeline (src/dataset.py)
  - Merge & unify formats
  - Train / Val / Test split
  - Save as JSONL
          │
          ▼
  LoRA Fine-Tuning (src/train.py)
  - Base: Phi-3-mini-4k or Flan-T5-base
  - PEFT LoRA config
  - Weights & Biases logging
          │
          ▼
  Evaluation (src/evaluate.py)
  - Accuracy, F1 per class
  - Hallucination Recall
  - Calibration Score
  - Tested on HaluEval + TruthfulQA (independent benchmark)
          │
          ▼
  ┌─────────────────────┐
  │   FastAPI Endpoint   │  POST /detect
  │   POST /detect       │  POST /batch-detect
  │   GET  /health       │  GET  /health
  └─────────────────────┘
          │
          ▼
  Gradio Demo UI
  (highlighted spans + confidence meter)
```

---

## 📁 Project Structure

```
hallucination-detector/
├── data/
│   ├── raw/                        # Auto-populated by dataset.py
│   └── processed/
│       ├── train.jsonl             # 28,000 samples
│       ├── val.jsonl               # 3,500 + 400 TruthfulQA
│       └── test.jsonl              # 3,500 + 417 TruthfulQA
├── src/
│   ├── config.py                   # All hyperparameters & paths
│   ├── dataset.py                  # Download, merge, process datasets
│   ├── train.py                    # LoRA fine-tuning script
│   ├── evaluate.py                 # Full evaluation suite
│   └── inference.py                # Single & batch prediction
├── api/
│   ├── main.py                     # FastAPI application
│   └── schemas.py                  # Pydantic request/response models
├── demo/
│   └── app.py                      # Gradio UI
├── notebooks/
│   └── 01_data_exploration.ipynb   # EDA notebook
├── tests/
│   ├── test_dataset.py
│   ├── test_inference.py
│   └── test_api.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download & process datasets
```bash
python src/dataset.py
```

### 3. Fine-tune the model
```bash
python src/train.py
```

### 4. Evaluate
```bash
python src/evaluate.py
```

### 5. Run the API
```bash
uvicorn api.main:app --reload --port 8000
```

### 6. Launch Gradio demo
```bash
python demo/app.py
```

---

## 📊 Benchmark Results

| Model | Accuracy | F1 (Hallucinated) | Hallucination Recall |
|-------|----------|-------------------|----------------------|
| Zero-shot GPT-3.5 | — | — | — |
| Fine-tuned Flan-T5-base | — | — | — |
| Fine-tuned Phi-3-mini | — | — | — |

*Fill after training*

---

## 🔌 API Usage

```python
import requests

response = requests.post("http://localhost:8000/detect", json={
    "prompt": "What year did Einstein win the Nobel Prize?",
    "response": "Einstein won the Nobel Prize in 1923 for his work on relativity."
})

print(response.json())
# {
#   "label": "hallucinated",
#   "confidence": 0.94,
#   "explanation": "Predicted hallucination with high confidence."
# }
```

---

## 📝 Key Design Decisions

- **No reference document required** — detects hallucinations intrinsically from prompt-response pairs
- **Two-dataset evaluation** — trained on HaluEval, also tested on TruthfulQA to verify generalization
- **LoRA not full fine-tuning** — parameter-efficient, runs on consumer hardware (8GB RAM)
- **Calibrated confidence** — outputs are probability-calibrated, not raw logits
- **Baseline comparison** — always compared against zero-shot prompted GPT-3.5 for honest benchmarking
