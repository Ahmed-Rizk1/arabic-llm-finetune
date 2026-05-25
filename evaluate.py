"""
evaluate.py — BLEU / ROUGE Evaluation on a Held-Out Sample.

Usage: python evaluate.py --n 50
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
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


def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH,
        dtype=None, load_in_4bit=True,
    )
    model.load_adapter(ADAPTER_DIR)
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def generate(model, tokenizer, instruction: str, max_new: int = 200) -> str:
    prompt = ALPACA_ARABIC_PROMPT.format(instruction, "", "")
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=max_new, use_cache=True)
    text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
    if "### الاستجابة:" in text:
        text = text.split("### الاستجابة:")[-1].strip()
    return text


def main(n: int = 50):
    print(f"⏳ Loading model …")
    model, tokenizer = load_model()

    print(f"⏳ Loading dataset (last {n} samples as held-out) …")
    ds = load_dataset("FreedomIntelligence/alpaca-gpt4-arabic", split="train")
    eval_set = ds.select(range(len(ds) - n, len(ds)))

    bleu = BLEU(tokenize="intl")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

    predictions, references = [], []
    rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    for i, sample in enumerate(eval_set):
        convo = sample["conversations"]
        instruction = next((t["value"] for t in convo if t["from"] == "human"), "")
        reference = next((t["value"] for t in convo if t["from"] == "gpt"), "")

        prediction = generate(model, tokenizer, instruction)
        predictions.append(prediction)
        references.append(reference)

        r = scorer.score(reference, prediction)
        for k in rouge_scores:
            rouge_scores[k].append(r[k].fmeasure)

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n}] evaluated")

    # BLEU (corpus-level)
    bleu_result = bleu.corpus_score(predictions, [references])

    results = {
        "n_samples": n,
        "bleu": round(bleu_result.score, 2),
        "rouge1": round(statistics.mean(rouge_scores["rouge1"]) * 100, 2),
        "rouge2": round(statistics.mean(rouge_scores["rouge2"]) * 100, 2),
        "rougeL": round(statistics.mean(rouge_scores["rougeL"]) * 100, 2),
    }

    print("\n" + "=" * 50)
    print("📊 EVALUATION RESULTS")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k:>10}: {v}")

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n✅ Saved to eval_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="Number of held-out samples")
    main(parser.parse_args().n)
