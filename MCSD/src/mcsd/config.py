from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal


@dataclass
class MCSDConfig:
    model_path: str = "/workspace/storage-shared/models/Qwen3-8B"
    train_path: str = "val.jsonl"
    output_dir: str = "outputs/mcsd-qwen3-8b"

    seed: int = 42
    max_steps: int = 1000
    epochs: int = 1
    per_device_item_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    criterion_weight: dict[str, float] = field(
        default_factory=lambda: {
            "helpfulness": 1.0,
            "correctness": 1.0,
            "coherence": 1.0,
            "complexity": 1.0,
            "verbosity": 1.0,
        }
    )

    max_seq_length: int = 4096
    max_prompt_tokens: int = 2048
    max_feedback_prompt_tokens: int = 3072

    initial_answer_new_tokens: int = 1024
    partial_new_words: int = 64
    max_segments_per_example: int = 32
    feedback_new_tokens: int = 192
    guided_new_tokens: int = 384
    min_guided_new_tokens: int = 8
    generation_batch_size: int = 4
    feedback_backend: Literal["local", "vllm"] = "vllm"
    feedback_concurrency: int = 8
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = ""
    vllm_api_key: str = "EMPTY"
    vllm_timeout: float = 120.0

    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    feedback_temperature: float = 0.3
    guided_temperature: float = 0.7
    repetition_penalty: float = 1.05

    disable_thinking: bool = True
    strip_thinking_blocks: bool = True

    kl_weight: float = 1.0
    kl_temperature: float = 1.0
    top_k_kl: int = 128
    ce_weight: float = 0.05

    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "bfloat16"
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    gradient_checkpointing_use_reentrant: bool = False
    load_in_4bit: bool = False

    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    logging_steps: int = 1
    debug_print_trajectories: bool = False
    tensorboard_log_dir: str = ""
    tensorboard_flush_secs: int = 30
    save_steps: int = 100
    num_workers: int = 0
    trust_remote_code: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "MCSDConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {', '.join(unknown)}")
        if "lora_target_modules" in data and isinstance(data["lora_target_modules"], list):
            data["lora_target_modules"] = tuple(data["lora_target_modules"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def load_config(path: str | Path | None) -> MCSDConfig:
    return MCSDConfig.from_json(path) if path else MCSDConfig()
