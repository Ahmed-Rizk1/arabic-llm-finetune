"""Gradio Inference Demo for the Arabic Fine-Tuned Llama-3 Model."""

import gradio as gr
import torch
from unsloth import FastLanguageModel

# ── Config ─────────────────────────────────────────────────────────────
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit"
ADAPTER_DIR = "arabic_model"
MAX_SEQ_LENGTH = 2048

ALPACA_ARABIC_PROMPT = """بناءً على التعليمات التالية، اكتب استجابة مناسبة للشكل أدناه.

### التعليمات:
{}

### المدخلات:
{}

### الاستجابة:
{}"""

# ── Load Model ─────────────────────────────────────────────────────────
print("⏳ Loading base model …")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
model.load_adapter(ADAPTER_DIR)
FastLanguageModel.for_inference(model)
print("✅ Model ready.")


def generate(instruction: str, input_ctx: str = "", max_tokens: int = 300) -> str:
    """Generate a response from the fine-tuned model."""
    prompt = ALPACA_ARABIC_PROMPT.format(instruction, input_ctx, "")
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, use_cache=True)
    text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    # Extract only the response part
    if "### الاستجابة:" in text:
        text = text.split("### الاستجابة:")[-1].strip()
    return text


# ── Gradio UI ──────────────────────────────────────────────────────────
demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="التعليمات (Instruction)", lines=3, rtl=True,
                   placeholder="اكتب سؤالك بالعربية هنا …"),
        gr.Textbox(label="المدخلات (Optional Context)", lines=2, rtl=True),
        gr.Slider(64, 512, value=300, step=32, label="Max Tokens"),
    ],
    outputs=gr.Textbox(label="الاستجابة (Response)", lines=10, rtl=True),
    title="🌙 Arabic Llama-3 — Fine-Tuned Demo",
    description="Llama-3-8B fine-tuned on Arabic GPT-4 instructions via QLoRA.",
    examples=[
        ["اكتب دالة بلغة بايثون تقوم بفحص ما إذا كانت الكلمة مقلوبة (Palindrome) أم لا.", "", 300],
        ["ما هي فوائد الذكاء الاصطناعي في مجال الطب؟", "", 300],
        ["اشرح مفهوم التعلم العميق بطريقة مبسطة.", "", 256],
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch(share=True)
