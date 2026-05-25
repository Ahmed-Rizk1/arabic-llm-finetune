#!/usr/bin/env python3
"""
run_pipeline.py — Main Orchestration Entry Point.

Sequentially executes the full Arabic LLM fine-tuning pipeline:
    1. Load training configuration from JSON.
    2. Initialize the 4-bit quantized base model via Unsloth.
    3. Inject LoRA adapters for parameter-efficient training.
    4. Load and preprocess the Arabic conversational dataset.
    5. Build and run the HuggingFace Trainer.
    6. Save the trained LoRA adapters to disk.

Usage:
    python run_pipeline.py                              # default config
    python run_pipeline.py --config configs/custom.json  # custom config
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Logging setup — professional, timestamped, single-stream
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipeline")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate the JSON training configuration.

    Args:
        config_path: Path to the JSON config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Loading config from '%s' …", config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    logger.info("Config loaded — sections: %s", list(config.keys()))
    return config


def main(config_path: str = "configs/train_config.json") -> None:
    """Execute the full fine-tuning pipeline.

    Args:
        config_path: Path to the training configuration JSON file.
    """
    pipeline_start = time.time()

    # ── Step 0: Configuration ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("   Arabic LLM Fine-Tuning Pipeline")
    logger.info("=" * 60)

    config = load_config(config_path)

    # ── Step 1: Model Initialization ───────────────────────────────────
    logger.info("─" * 60)
    logger.info("[1/5] Initializing base model …")
    logger.info("─" * 60)

    from src.model_utils import inject_lora_adapters, load_base_model, save_model

    model, tokenizer = load_base_model(config)

    # ── Step 2: LoRA Adapter Injection ─────────────────────────────────
    logger.info("─" * 60)
    logger.info("[2/5] Injecting LoRA adapters …")
    logger.info("─" * 60)

    model = inject_lora_adapters(model, config)

    # ── Step 3: Data Processing ────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("[3/5] Loading & processing dataset …")
    logger.info("─" * 60)

    from src.data_processor import load_arabic_dataset, prepare_dataset

    raw_dataset = load_arabic_dataset(
        dataset_name=config["dataset"]["name"],
        split=config["dataset"]["split"],
    )
    train_dataset = prepare_dataset(raw_dataset, tokenizer, config)

    # ── Step 4: Training ───────────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("[4/5] Building trainer & starting fine-tuning …")
    logger.info("─" * 60)

    from src.trainer import build_trainer, run_training

    trainer = build_trainer(model, tokenizer, train_dataset, config)
    metrics = run_training(trainer)

    # ── Step 5: Save Artifacts ─────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("[5/5] Saving model adapters …")
    logger.info("─" * 60)

    save_dir = config["save"]["adapter_dir"]
    save_model(model, tokenizer, save_dir)

    # ── Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    logger.info("=" * 60)
    logger.info("   Pipeline Complete")
    logger.info("   Total time : %.1f s (%.1f min)", elapsed, elapsed / 60)
    logger.info("   Final loss : %.4f", metrics.get("train_loss", -1))
    logger.info("   Adapters   : %s/", save_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Arabic LLM Fine-Tuning Pipeline (Unsloth + QLoRA)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.json",
        help="Path to the JSON training configuration file.",
    )
    args = parser.parse_args()
    main(config_path=args.config)
