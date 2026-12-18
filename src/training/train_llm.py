import os
import sys
import json
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datasets import load_dataset
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from src.models.pretrained.config import LLMConfig
from src.models.pretrained.lora_llm import (
    build_lora_model,
    build_prompt_messages,
    format_target_from_serialized,
)


def tokenize_with_loss_masking(example, tokenizer, cfg: LLMConfig):
    """Chỉ tính Cross-Entropy Loss trên phần token câu trả lời JSON (mask prompt = -100)."""
    prompt_msgs = build_prompt_messages(example["source"], output_format=cfg.output_format)
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )

    target_text = format_target_from_serialized(
        example["target_serialized"],
        output_format=cfg.output_format,
        sort_triples=cfg.sort_triples,
    ) + tokenizer.eos_token

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

    input_ids = (prompt_ids + target_ids)[: cfg.max_seq_length]
    labels = ([-100] * len(prompt_ids) + target_ids)[: cfg.max_seq_length]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def prepare_split(jsonl_path: str, tokenizer, cfg: LLMConfig):
    ds = load_dataset("json", data_files=jsonl_path, split="train")
    return ds.map(
        lambda x: tokenize_with_loss_masking(x, tokenizer, cfg),
        remove_columns=ds.column_names,
    )


def train_llm(cfg: LLMConfig):
    t0 = time.time()
    out_dir = os.path.join("runs", cfg.run_name)
    os.makedirs(out_dir, exist_ok=True)

    model, tokenizer = build_lora_model(cfg)
    train_ds = prepare_split(cfg.train_file, tokenizer, cfg)
    val_ds = prepare_split(cfg.val_file, tokenizer, cfg)

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=25,
        bf16=cfg.bf16,
        fp16=not cfg.bf16,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, label_pad_token_id=-100
        ),
    )
    trainer.train()

    adapter_dir = os.path.join(out_dir, "best_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    cfg_dict = cfg.to_dict()
    cfg_dict["train_time_minutes"] = round((time.time() - t0) / 60, 2)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2, ensure_ascii=False)

    print(f"Hoàn tất huấn luyện trong {cfg_dict['train_time_minutes']} phút! Adapter: {adapter_dir}")


if __name__ == "__main__":
    train_llm(LLMConfig())