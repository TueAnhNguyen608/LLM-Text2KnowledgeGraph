import os
import sys
import json
import inspect

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from src.models.pretrained.config import LLMConfig
from src.models.pretrained.lora_llm import build_lora_model, format_prompt


def prepare_split(jsonl_path: str):
    ds = load_dataset("json", data_files=jsonl_path, split="train")
    return ds.map(lambda x: {"text": format_prompt(x["source"], x["target_serialized"])})


def train_llm(cfg: LLMConfig):
    out_dir = os.path.join("runs", cfg.run_name)
    os.makedirs(out_dir, exist_ok=True)

    train_ds = prepare_split(cfg.train_file)
    val_ds = prepare_split(cfg.val_file)
    model, tokenizer = build_lora_model(cfg)

    sft_kwargs = dict(
        output_dir=out_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=25,
        bf16=cfg.bf16,
        fp16=not cfg.bf16,
        dataset_text_field="text",
        report_to="none",
    )

    sig_params = inspect.signature(SFTConfig.__init__).parameters
    if "max_seq_length" in sig_params:
        sft_kwargs["max_seq_length"] = cfg.max_seq_length
    elif "max_length" in sig_params:
        sft_kwargs["max_length"] = cfg.max_seq_length

    sft_config = SFTConfig(**sft_kwargs)

    trainer_kwargs = dict(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_config,
    )
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    adapter_dir = os.path.join(out_dir, "best_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print(f"Hoàn tất huấn luyện! Adapter đã lưu tại: {adapter_dir}")


if __name__ == "__main__":
    train_llm(LLMConfig())