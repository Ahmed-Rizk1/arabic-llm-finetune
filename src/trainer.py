"""
trainer.py — Trainer Configuration & Execution.

Sets up the HuggingFace ``Trainer`` with:
- ``DataCollatorForSeq2Seq`` for dynamic per-batch padding (avoids wasting
  compute on padding tokens across the full dataset).
- ``remove_unused_columns=False`` so the Trainer does not strip columns
  that the collator needs (``input_ids``, ``attention_mask``, ``labels``).
- Native Weights & Biases (W&B) integration for live experiment tracking.
- Mixed-precision (fp16/bf16) auto-detection based on GPU capability.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from transformers import (
    DataCollatorForSeq2Seq,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def _configure_wandb(config: dict[str, Any]) -> None:
    """Set W&B environment variables from the config before Trainer init.

    Args:
        config: Full training config dict (reads ``wandb`` sub-key).
    """
    wandb_cfg = config.get("wandb", {})
    if wandb_cfg.get("project"):
        os.environ["WANDB_PROJECT"] = wandb_cfg["project"]
    if wandb_cfg.get("run_name"):
        os.environ["WANDB_NAME"] = wandb_cfg["run_name"]
    logger.info(
        "W&B configured — project='%s', run='%s'",
        wandb_cfg.get("project", "default"),
        wandb_cfg.get("run_name", "auto"),
    )


def _build_training_args(config: dict[str, Any]) -> TrainingArguments:
    """Build ``TrainingArguments`` from the config, with fp16/bf16 auto-detect.

    The precision flag is resolved at runtime:
    - ``bf16=True`` if the GPU supports BF16 (A100, 3090, 4090, …)
    - ``fp16=True`` otherwise (T4, V100, …)

    This avoids hardcoding and lets the same config run portably across
    different Colab / cloud GPU tiers.

    Args:
        config: Full training config dict (reads ``training`` sub-key).

    Returns:
        Configured ``TrainingArguments`` instance.
    """
    t_cfg = config["training"]

    bf16_supported = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False

    args = TrainingArguments(
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        warmup_steps=t_cfg["warmup_steps"],
        max_steps=t_cfg["max_steps"],
        learning_rate=t_cfg["learning_rate"],
        fp16=not bf16_supported,
        bf16=bf16_supported,
        logging_steps=t_cfg["logging_steps"],
        optim=t_cfg["optim"],
        weight_decay=t_cfg["weight_decay"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        seed=t_cfg["seed"],
        output_dir=t_cfg["output_dir"],
        remove_unused_columns=t_cfg["remove_unused_columns"],
        report_to=t_cfg["report_to"],
    )

    logger.info(
        "TrainingArguments built — batch=%d, grad_accum=%d, max_steps=%d, lr=%.1e, precision=%s",
        args.per_device_train_batch_size,
        args.gradient_accumulation_steps,
        args.max_steps,
        args.learning_rate,
        "bf16" if bf16_supported else "fp16",
    )

    return args


def build_trainer(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Any,
    config: dict[str, Any],
) -> Trainer:
    """Assemble the complete ``Trainer`` ready for ``.train()``.

    Key design decisions:
    - ``DataCollatorForSeq2Seq`` dynamically pads each batch to the
      longest sequence *in that batch* (not the global max), saving
      significant GPU memory and compute.
    - ``remove_unused_columns=False`` prevents the Trainer from dropping
      ``labels`` or ``attention_mask`` before they reach the collator.

    Args:
        model: The LoRA-adapted model.
        tokenizer: The model's tokenizer.
        train_dataset: Tokenized, column-cleaned training dataset.
        config: Full training config dict.

    Returns:
        A configured ``Trainer`` instance.
    """
    _configure_wandb(config)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    training_args = _build_training_args(config)

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
        args=training_args,
    )

    logger.info("Trainer assembled and ready.")
    return trainer


def run_training(trainer: Trainer) -> dict[str, float]:
    """Execute the training loop and return summary metrics.

    Args:
        trainer: A fully configured ``Trainer``.

    Returns:
        Training statistics dict (loss, runtime, samples/sec, etc.).
    """
    logger.info("Starting training …")
    stats = trainer.train()

    metrics = stats.metrics
    logger.info(
        "Training complete — loss=%.4f, runtime=%.1fs, samples/sec=%.2f",
        metrics.get("train_loss", -1),
        metrics.get("train_runtime", -1),
        metrics.get("train_samples_per_second", -1),
    )

    return metrics
