import torch
from dataclasses import dataclass, field, asdict


def _detect_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


@dataclass
class LLMConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    use_4bit: bool = False
    max_seq_length: int = 512

    # Format đầu ra: "json" (khuyến nghị) hoặc "linear"
    output_format: str = "json"
    sort_triples: bool = True

    # LoRA all-linear (đã cấu hình đầy đủ 7 lớp tuyến tính)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ])

    train_file: str = "data/processed/train.jsonl"
    val_file: str = "data/processed/val.jsonl"
    test_file: str = "data/processed/test.jsonl"

    run_name: str = "qwen2.5_1.5b_lora_json"
    num_epochs: int = 3
    batch_size: int = 8
    grad_accum_steps: int = 2
    learning_rate: float = 1.5e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    seed: int = 42
    bf16: bool = field(default_factory=_detect_bf16)

    # Inference & Decoding
    eval_batch_size: int = 16
    max_new_tokens: int = 256
    repetition_penalty: float = 1.05
    num_beams: int = 1

    def to_dict(self):
        return asdict(self)