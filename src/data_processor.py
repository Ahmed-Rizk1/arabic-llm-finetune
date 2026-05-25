"""
data_processor.py — Data Engineering Pipeline for Arabic Conversational Datasets.

Handles the complete data transformation lifecycle:
1. Loads the raw ShareGPT-style conversational dataset from Hugging Face.
2. Parses multi-turn conversations (human/gpt roles) into a flat Arabic
   Alpaca prompt template.
3. Tokenizes formatted prompts via the Llama-3 tokenizer.
4. Maps tokenized outputs to causal LM signatures (input_ids, attention_mask,
   labels) and removes raw unused columns.
"""

from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Arabic Alpaca Prompt Template
# ---------------------------------------------------------------------------
# This template is critical for separating instruction, optional context, and
# the expected response — enabling the model to learn the causal boundary
# between the question and the answer during supervised fine-tuning.
# ---------------------------------------------------------------------------
ALPACA_ARABIC_TEMPLATE: str = (
    "بناءً على التعليمات التالية، اكتب استجابة مناسبة للشكل أدناه.\n\n"
    "### التعليمات:\n{instruction}\n\n"
    "### المدخلات:\n{input}\n\n"
    "### الاستجابة:\n{output}"
)

EOS_TOKEN: str = "<|end_of_text|>"


def load_arabic_dataset(
    dataset_name: str,
    split: str = "train",
) -> Dataset:
    """Load a conversational Arabic dataset from the Hugging Face Hub.

    Args:
        dataset_name: Fully-qualified HF dataset identifier
            (e.g. ``"FreedomIntelligence/alpaca-gpt4-arabic"``).
        split: Dataset split to load.

    Returns:
        The raw :class:`datasets.Dataset` object.
    """
    logger.info("Loading dataset '%s' (split=%s) …", dataset_name, split)
    dataset = load_dataset(dataset_name, split=split)
    logger.info("Dataset loaded — %d samples.", len(dataset))
    return dataset


def _parse_conversation(
    conversation: list[dict[str, str]],
    human_role: str = "human",
    assistant_role: str = "gpt",
) -> tuple[str, str]:
    """Extract (instruction, output) from a ShareGPT-style conversation.

    The function iterates over conversation turns, picks the *last* human
    turn as ``instruction`` and the *last* assistant turn as ``output``.

    Args:
        conversation: List of ``{"from": role, "value": text}`` dicts.
        human_role: Role tag for the human speaker.
        assistant_role: Role tag for the assistant speaker.

    Returns:
        A ``(instruction, output)`` tuple.
    """
    instruction = ""
    output = ""
    for turn in conversation:
        role = turn.get("from", "")
        value = turn.get("value", "")
        if role == human_role:
            instruction = value
        elif role == assistant_role:
            output = value
    return instruction, output


def _format_and_tokenize(
    examples: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
    conversation_key: str = "conversations",
    human_role: str = "human",
    assistant_role: str = "gpt",
) -> dict[str, list]:
    """Batch-map function: format → tokenize → produce causal LM labels.

    This is the core data-engineering kernel applied via
    :meth:`datasets.Dataset.map`.

    Steps:
        1. Parse each conversation into ``(instruction, output)``.
        2. Embed into the Arabic Alpaca template and append EOS.
        3. Tokenize with truncation (no padding — the ``DataCollator``
           handles dynamic padding per batch at training time).
        4. Copy ``input_ids`` → ``labels`` for causal language-model loss.

    Args:
        examples: Batched examples dict from ``Dataset.map``.
        tokenizer: Pre-loaded Llama-3 tokenizer.
        max_seq_length: Maximum token length for truncation.
        conversation_key: Column name holding conversation lists.
        human_role: Tag for human turns.
        assistant_role: Tag for GPT turns.

    Returns:
        Dict with ``input_ids``, ``attention_mask``, and ``labels``.
    """
    conversations: list[list[dict]] = examples[conversation_key]
    formatted_texts: list[str] = []

    for convo in conversations:
        instruction, output = _parse_conversation(
            convo,
            human_role=human_role,
            assistant_role=assistant_role,
        )
        text = ALPACA_ARABIC_TEMPLATE.format(
            instruction=instruction,
            input="",
            output=output,
        ) + EOS_TOKEN
        formatted_texts.append(text)

    # Tokenize — padding=False because DataCollatorForSeq2Seq pads
    # dynamically per-batch at training time (memory efficient).
    tokenized = tokenizer(
        formatted_texts,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )

    # For causal LM: labels == input_ids (the model predicts next token).
    tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]

    return tokenized


def prepare_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: dict[str, Any],
) -> Dataset:
    """End-to-end dataset preparation: format, tokenize, and clean columns.

    Args:
        dataset: Raw HF dataset with a conversations column.
        tokenizer: The model's tokenizer.
        config: Full training config dict (must contain ``dataset`` and
            ``model`` sub-keys).

    Returns:
        Processed :class:`datasets.Dataset` with only ``input_ids``,
        ``attention_mask``, and ``labels`` columns.
    """
    ds_cfg = config["dataset"]
    max_seq_length: int = config["model"]["max_seq_length"]

    logger.info("Tokenizing & formatting dataset (max_seq_length=%d) …", max_seq_length)

    processed = dataset.map(
        lambda batch: _format_and_tokenize(
            batch,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            conversation_key=ds_cfg.get("conversation_key", "conversations"),
            human_role=ds_cfg.get("human_role", "human"),
            assistant_role=ds_cfg.get("assistant_role", "gpt"),
        ),
        batched=True,
        remove_columns=dataset.column_names,
    )

    logger.info(
        "Dataset ready — %d samples, columns: %s",
        len(processed),
        processed.column_names,
    )
    return processed
