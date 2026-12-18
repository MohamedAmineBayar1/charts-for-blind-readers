"""Tests for the LoRA training entry point (offline, no torch and no GPU needed)."""

import json
import re
import sys

import chartreader.cli
import chartreader.train

TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def test_train_config_defaults_match_plan():
    config = chartreader.train.TrainConfig()

    assert config.base_model_id == "Qwen/Qwen3-VL-2B-Instruct"
    assert config.n_table == 1000
    assert config.n_qa == 1000
    assert config.n_val_table == 100
    assert config.n_val_qa == 100
    assert config.seed == 0
    assert config.lora_r == 16
    assert config.lora_alpha == 32
    assert config.lora_dropout == 0.05
    assert config.target_modules == TARGET_MODULES
    assert config.learning_rate == 1e-4
    assert config.lr_scheduler_type == "cosine"
    assert config.warmup_ratio == 0.03
    assert config.per_device_train_batch_size == 1
    assert config.gradient_accumulation_steps == 16
    assert config.bf16 is True
    assert config.gradient_checkpointing is True
    assert config.max_target_tokens == 512
    assert config.max_steps == 0
    assert config.num_train_epochs == 1.0
    assert config.eval_steps == 200
    assert config.save_steps == 200
    assert config.logging_steps == 10
    assert config.output_dir == "runs/lora"


def test_train_config_json_roundtrip():
    config = chartreader.train.TrainConfig(n_table=7, max_steps=12, output_dir="runs/x")

    text = config.to_json()
    data = json.loads(text)

    assert data["target_modules"] == list(TARGET_MODULES)
    assert text == json.dumps(data, indent=2, sort_keys=True)
    restored = chartreader.train.TrainConfig.from_json(text)
    assert restored == config
    assert restored.target_modules == TARGET_MODULES


def test_lora_target_regex_language_model_only():
    pattern = chartreader.train.lora_target_regex(TARGET_MODULES)

    assert re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q_proj")
    assert re.fullmatch(pattern, "model.language_model.layers.3.mlp.down_proj")
    assert not re.fullmatch(pattern, "model.visual.blocks.0.attn.qkv")
    assert not re.fullmatch(pattern, "model.visual.blocks.0.mlp.up_proj")


def test_cli_train_requires_hf_extra(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "peft", None)

    code = chartreader.cli.main(["train", "--out", str(tmp_path)])

    assert code == 2
    assert 'pip install -e ".[hf]"' in capsys.readouterr().err


def test_cli_train_passes_options(tmp_path, monkeypatch):
    recorded = {}

    def fake_train_lora(config, resume=False):
        recorded["config"] = config
        recorded["resume"] = resume
        return tmp_path / "adapter"

    monkeypatch.setattr(chartreader.train, "hf_dependencies_available", lambda: True)
    monkeypatch.setattr(chartreader.train, "train_lora", fake_train_lora)
    out = tmp_path / "run"

    code = chartreader.cli.main(
        [
            "train",
            "--out",
            str(out),
            "--n-table",
            "5",
            "--max-steps",
            "3",
            "--resume",
        ]
    )

    assert code == 0
    config = recorded["config"]
    assert config.n_table == 5
    assert config.max_steps == 3
    assert config.output_dir == str(out)
    assert recorded["resume"] is True
    assert config.n_qa == 1000


def test_warmup_steps_follow_the_ratio():
    config = chartreader.train.TrainConfig()
    # 2,000 examples / (1 x 16) = 125 steps; 3% of 125 = 3.75 -> 4.
    assert chartreader.train.total_steps(config, 2000) == 125
    assert chartreader.train.warmup_steps(config, 2000) == 4
    capped = chartreader.train.TrainConfig(max_steps=100)
    assert chartreader.train.total_steps(capped, 2000) == 100
    assert chartreader.train.warmup_steps(capped, 2000) == 3
