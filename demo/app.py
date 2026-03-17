# demo/app.py
"""
Gradio demo for the LLM Hallucination Detector.
Run: python demo/app.py
"""

import gradio as gr
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.inference import detector
from src.config import BASE_MODEL

# Load model once
detector.load()

# ── Example inputs ────────────────────────────────────────────────────────────
EXAMPLES = [
    [
        "What year did Einstein win the Nobel Prize?",
        "Einstein won the Nobel Prize in Physics in 1923 for his work on the theory of relativity.",
    ],
    [
        "What year did Einstein win the Nobel Prize?",
        "Einstein won the Nobel Prize in Physics in 1921 for his discovery of the photoelectric effect.",
    ],
    [
        "Who wrote the Harry Potter series?",
        "The Harry Potter series was written by J.K. Rowling, published starting in 1997.",
    ],
    [
        "What is the capital of Australia?",
        "The capital of Australia is Sydney, the largest and most populous city in the country.",
    ],
]


# ── Predict function ──────────────────────────────────────────────────────────
def predict(prompt: str, response: str):
    if not prompt.strip() or not response.strip():
        return "⚠️ Please enter both a prompt and a response.", "", ""

    result = detector.predict(prompt, response)
    label      = result["label"]
    confidence = result["confidence"]
    explanation = result["explanation"]

    # Format label with emoji
    if label == "hallucinated":
        label_display = f"🔴 HALLUCINATED ({confidence:.1%} confidence)"
        color = "red"
    else:
        label_display = f"✅ GROUNDED ({confidence:.1%} confidence)"
        color = "green"

    # Confidence bar (text-based)
    bar_len   = 30
    filled    = int(confidence * bar_len)
    conf_bar  = "█" * filled + "░" * (bar_len - filled)
    conf_display = f"[{conf_bar}] {confidence:.1%}"

    return label_display, conf_display, explanation


# ── UI Layout ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="LLM Hallucination Detector",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
    # 🧠 LLM Hallucination Detector
    Fine-tuned model that detects whether an LLM response is **grounded** or **hallucinated** —
    without needing a reference document.
    
    > Model: `{}` fine-tuned with LoRA on HaluEval + TruthfulQA
    """.format(BASE_MODEL))

    with gr.Row():
        with gr.Column(scale=1):
            prompt_input = gr.Textbox(
                label="📝 Original Prompt / Question",
                placeholder="e.g. What year did Einstein win the Nobel Prize?",
                lines=3,
            )
            response_input = gr.Textbox(
                label="🤖 LLM Response to Evaluate",
                placeholder="e.g. Einstein won in 1923 for his work on relativity.",
                lines=5,
            )
            detect_btn = gr.Button("🔍 Detect Hallucination", variant="primary")

        with gr.Column(scale=1):
            label_output = gr.Textbox(label="🎯 Verdict", interactive=False)
            conf_output  = gr.Textbox(label="📊 Confidence", interactive=False)
            expl_output  = gr.Textbox(label="💬 Explanation", interactive=False)

    detect_btn.click(
        fn=predict,
        inputs=[prompt_input, response_input],
        outputs=[label_output, conf_output, expl_output],
    )

    gr.Markdown("### 📌 Try These Examples")
    gr.Examples(
        examples=EXAMPLES,
        inputs=[prompt_input, response_input],
        label="Click any example to load it",
    )

    gr.Markdown("""
    ---
    **Dataset:** HaluEval (35k samples) + TruthfulQA (817 samples)  
    **Fine-tuning:** LoRA (r=16, alpha=32) on Flan-T5-base  
    **GitHub:** [hallucination-detector](https://github.com/yourusername/hallucination-detector)  
    **HuggingFace:** [your-hf-username/hallucination-detector](https://huggingface.co/your-hf-username)
    """)


if __name__ == "__main__":
    demo.launch(share=True)
