# src/config.py
"""
Central configuration for the LLM Hallucination Detector.
Change model, hyperparameters, and paths here only.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent
DATA_RAW       = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODEL_DIR      = BASE_DIR / "models"
LOG_DIR        = BASE_DIR / "logs"

# ── Dataset ───────────────────────────────────────────────────────────────────
HALUEVAL_NAME    = "pminervini/HaluEval"
HALUEVAL_SUBSET  = "dialogue"
TRUTHFULQA_NAME  = "truthful_qa"
TRUTHFULQA_SUB   = "generation"

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
RANDOM_SEED = 42
MAX_TRAIN_SAMPLES    = 5000
MAX_VAL_SAMPLES      = 800
RESUME_FROM_CHECKPOINT = True
CHECKPOINT_DIR       = MODEL_DIR / "checkpoints"

# ── Labels ────────────────────────────────────────────────────────────────────
LABEL2ID = {
    "grounded":    0,
    "hallucinated": 1,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)

# ── Model ─────────────────────────────────────────────────────────────────────
# Options:
#   "google/flan-t5-base"           — 250M params, fastest, good for CPU
#   "microsoft/Phi-3-mini-4k-instruct" — 3.8B params, best quality, needs more RAM
BASE_MODEL = "google/flan-t5-base"   # Switch to Phi-3 if you have GPU

MAX_INPUT_LENGTH  = 512   # Max tokens for prompt + response combined
MAX_TARGET_LENGTH = 16    # For seq2seq models (label token)

# ── LoRA Config ───────────────────────────────────────────────────────────────
LORA_R           = 16      # LoRA rank — higher = more params, better quality
LORA_ALPHA       = 32      # Scaling factor (usually 2x rank)
LORA_DROPOUT     = 0.1
LORA_TARGET_MODULES = ["q", "v"]   # Attention layers to apply LoRA to

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE         = 16
GRAD_ACCUM_STEPS   = 2      # Effective batch = 8 * 4 = 32
NUM_EPOCHS         = 2
LEARNING_RATE      = 3e-4
WEIGHT_DECAY       = 0.01
WARMUP_RATIO       = 0.05
FP16               = False  # Set True if you have GPU
SAVE_STEPS         = 200
EVAL_STEPS         = 200
LOGGING_STEPS      = 50

# ── Inference ─────────────────────────────────────────────────────────────────
HALLUCINATION_THRESHOLD = 0.50   # Probability above this = hallucinated
MODEL_CHECKPOINT        = MODEL_DIR / "best_model"

# ── Weights & Biases ──────────────────────────────────────────────────────────
WANDB_PROJECT = "hallucination-detector"
WANDB_ENTITY  = None   # Set to your W&B username

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Prompt Template ───────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """Determine if the following response contains hallucinations.

Question: {prompt}
Response: {response}

Does this response contain hallucinated or false information?
Answer with only: grounded or hallucinated"""
