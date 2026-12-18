"""LoRA fine-tuning of Qwen3-VL on ChartQA train (needs the `hf` extra)."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from chartreader.eval import git_commit
from chartreader.sft import SFTCollator
from chartreader.train_data import build_mixture

_LOGGER = logging.getLogger(__name__)

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
TRAIN_LOG = "train_log.jsonl"
ADAPTER_DIR = "adapter"
CHECKPOINT_DIR = "checkpoints"
TRAINING_CONFIG = "training_config.json"
HF_EXTRA_HINT = 'pip install -e ".[hf]"'


@dataclass
class TrainConfig:
    """Every hyperparameter, data size and seed of one LoRA training run."""

    base_model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    n_table: int = 1000
    n_qa: int = 1000
    n_val_table: int = 100
    n_val_qa: int = 100
    seed: int = 0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    bf16: bool = True
    gradient_checkpointing: bool = True
    max_target_tokens: int = 512
    max_steps: int = 0
    num_train_epochs: float = 1.0
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 10
    output_dir: str = "runs/lora"

    def to_json(self) -> str:
        """Return the config as JSON with sorted keys; tuples become lists."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TrainConfig":
        """Rebuild a config written by `to_json`, restoring `target_modules` as a tuple."""
        data: dict[str, Any] = json.loads(text)
        data["target_modules"] = tuple(data["target_modules"])
        return cls(**data)


def lora_target_regex(names: Sequence[str]) -> str:
    """Return a regex matching `names` only inside the language model, never the vision tower."""
    if not names:
        raise ValueError("at least one LoRA target module name is required")
    joined = "|".join(re.escape(name) for name in names)
    # Qwen3-VL keeps the vision tower under `model.visual` and the LM under
    # `model.language_model`, so excluding "visual" freezes the tower.
    return rf"^(?!.*visual).*language_model.*\.({joined})$"


def total_steps(config: TrainConfig, n_train: int) -> int:
    """Optimiser steps of the run: `max_steps`, or every example once per epoch."""
    if config.max_steps > 0:
        return config.max_steps
    batch = config.per_device_train_batch_size * config.gradient_accumulation_steps
    return math.ceil(math.ceil(n_train / batch) * config.num_train_epochs)


def warmup_steps(config: TrainConfig, n_train: int) -> int:
    """Warmup length in steps: `warmup_ratio` of the run, rounded up."""
    return math.ceil(config.warmup_ratio * total_steps(config, n_train))


def hf_dependencies_available() -> bool:
    """Return whether torch, transformers and peft can all be imported."""
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _jsonl_log_callback(base_class: type) -> type:
    """Build a TrainerCallback that appends each logged metric dict to a JSONL file."""

    class JsonlLogCallback(base_class):  # type: ignore[misc, valid-type]
        """Write every `on_log` record as one JSON line, so a killed run keeps its log."""

        def __init__(self, path: Path) -> None:
            """Store the file the records are appended to."""
            super().__init__()
            self.path = path

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: Optional[dict[str, Any]] = None,
            **kwargs: Any,
        ) -> None:
            """Append the step and its numeric values (loss, learning rate, eval loss)."""
            if not logs:
                return
            record: dict[str, Any] = {"step": state.global_step}
            for key, value in logs.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    record[key] = value
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")

    return JsonlLogCallback


def train_lora(config: TrainConfig, resume: bool = False) -> Path:
    """Fine-tune the base model with LoRA on ChartQA train and save the adapter folder."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_examples = build_mixture("train", config.n_table, config.n_qa, config.seed)
    val_examples = build_mixture("val", config.n_val_table, config.n_val_qa, config.seed)
    if not train_examples:
        raise ValueError("no training examples: check n_table, n_qa and the dataset")
    _LOGGER.info(
        "training on %d examples, validating on %d", len(train_examples), len(val_examples)
    )

    processor = AutoProcessor.from_pretrained(config.base_model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        config.base_model_id, dtype=torch.bfloat16
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
        # Cached attention conflicts with checkpointing and would be recomputed anyway.
        model.config.use_cache = False

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=lora_target_regex(config.target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir / CHECKPOINT_DIR),
        remove_unused_columns=False,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        report_to=[],
        dataloader_num_workers=2,
        seed=config.seed,
        bf16=config.bf16,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        # transformers 5 dropped warmup_ratio; pass the same warmup as a step count.
        warmup_steps=warmup_steps(config, len(train_examples)),
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        max_steps=-1 if config.max_steps == 0 else config.max_steps,
        num_train_epochs=config.num_train_epochs,
    )

    log_path = output_dir / TRAIN_LOG
    if not resume and log_path.exists():
        # A fresh run must not mix its log with the records of an earlier one.
        log_path.unlink()
    log_callback = _jsonl_log_callback(TrainerCallback)(log_path)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=list(train_examples),
        eval_dataset=list(val_examples),
        data_collator=SFTCollator(processor, config.max_target_tokens),
        callbacks=[log_callback],
    )
    trainer.train(resume_from_checkpoint=True if resume else None)

    adapter_dir = output_dir / ADAPTER_DIR
    model.save_pretrained(adapter_dir)
    metadata = {
        **asdict(config),
        "git_commit": git_commit(),
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "best_eval_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    (adapter_dir / TRAINING_CONFIG).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if log_path.exists():
        shutil.copyfile(log_path, adapter_dir / TRAIN_LOG)
    _LOGGER.info("adapter saved to %s", adapter_dir)
    return adapter_dir
