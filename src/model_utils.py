"""
model_utils.py — Model Initialization & LoRA Adapter Injection.

Provides a clean interface for:
1. Loading the base 4-bit quantized Llama-3 model via Unsloth's
   ``FastLanguageModel`` (which patches the HF model for 2× faster training
   and ~60 % less VRAM).
2. Injecting parameter-efficient LoRA adapters into the target attention
   and MLP projection modules.
"""

from __future__ import annotations

import logging
from typing import Any

from unsloth import FastLanguageModel

logger = logging.getLogger(__name__)


def load_base_model(
    config: dict[str, Any],
) -> tuple[Any, Any]:
    """Load the base quantized language model and its tokenizer.

    Uses Unsloth's ``FastLanguageModel.from_pretrained`` which automatically
    applies memory-efficient 4-bit NF4 quantization via ``bitsandbytes``,
    patches ``RoPE`` scaling, and enables ``xformers`` / ``flash-attention``
    kernels when available.

    Args:
        config: Full training config dict (reads the ``model`` sub-key).

    Returns:
        A ``(model, tokenizer)`` tuple ready for adapter injection.
    """
    model_cfg = config["model"]

    logger.info(
        "Loading base model '%s' (4-bit=%s, max_seq=%d) …",
        model_cfg["name"],
        model_cfg["load_in_4bit"],
        model_cfg["max_seq_length"],
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["name"],
        max_seq_length=model_cfg["max_seq_length"],
        dtype=model_cfg.get("dtype"),
        load_in_4bit=model_cfg["load_in_4bit"],
    )

    logger.info("Base model loaded successfully.")
    return model, tokenizer


def inject_lora_adapters(
    model: Any,
    config: dict[str, Any],
) -> Any:
    """Apply LoRA (Low-Rank Adaptation) adapters to the base model.

    Only the low-rank decomposition matrices are trainable — the frozen
    base weights remain in 4-bit NF4.  This setup trains **< 2 %** of
    total parameters while preserving the pretrained knowledge.

    Target modules include all attention projections (Q/K/V/O) and the
    gated MLP projections (gate/up/down), maximizing adaptation surface
    across both the self-attention and feed-forward sub-layers.

    Args:
        model: The base ``FastLanguageModel`` instance.
        config: Full training config dict (reads the ``lora`` sub-key).

    Returns:
        The model with LoRA adapters injected and gradient checkpointing
        enabled (Unsloth's optimized variant).
    """
    lora_cfg = config["lora"]

    logger.info(
        "Injecting LoRA adapters (r=%d, alpha=%d, targets=%s) …",
        lora_cfg["r"],
        lora_cfg["lora_alpha"],
        lora_cfg["target_modules"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        target_modules=lora_cfg["target_modules"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        use_gradient_checkpointing=lora_cfg["use_gradient_checkpointing"],
        random_state=lora_cfg["random_state"],
    )

    # Log trainable vs. total parameter counts for transparency.
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / total_params if total_params else 0.0

    logger.info(
        "LoRA injected — trainable: %s / %s (%.2f %%)",
        f"{trainable_params:,}",
        f"{total_params:,}",
        trainable_pct,
    )

    return model


def save_model(
    model: Any,
    tokenizer: Any,
    save_dir: str,
) -> None:
    """Persist LoRA adapters and tokenizer to disk.

    Only the adapter weights (≈ 160 MB) are saved — not the full 8 B
    parameter base model, keeping the artifact lightweight.

    Args:
        model: The fine-tuned model with LoRA adapters.
        tokenizer: The associated tokenizer.
        save_dir: Directory path for adapter and tokenizer files.
    """
    logger.info("Saving LoRA adapters → '%s' …", save_dir)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info("Model and tokenizer saved successfully.")
