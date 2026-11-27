import os
import sys
import json
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datasets import load_dataset
from src.models.pretrained.config import LLMConfig
from src.models.pretrained.lora_llm import load_lora_for_inference, format_prompt
from src.train.evaluate import compute_metrics, evaluate_by_num_triples


def evaluate_llm(cfg: LLMConfig):
    run_dir = os.path.join("runs", cfg.run_name)
    adapter_dir = os.path.join(run_dir, "best_adapter")

    model, tokenizer = load_lora_for_inference(cfg.model_name, adapter_dir, bf16=cfg.bf16)
    test_ds = load_dataset("json", data_files=cfg.test_file, split="train")

    prompts = [format_prompt(x["source"]) for x in test_ds]
    all_golds = [x["target_serialized"] for x in test_ds]
    all_preds = []

    for i in tqdm(range(0, len(prompts), cfg.eval_batch_size), desc=f"Evaluating {cfg.run_name}"):
        batch = prompts[i : i + cfg.eval_batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for seq in outputs:
            pred = tokenizer.decode(seq[input_len:], skip_special_tokens=True).strip()
            all_preds.append(pred)

    num_triples = [g.count("[SEP]") + 1 if "|" in g else 0 for g in all_golds]

    overall = compute_metrics(all_preds, all_golds)
    by_num = evaluate_by_num_triples(all_preds, all_golds, num_triples)

    result = {
        "model_name": cfg.model_name,
        "overall": overall,
        "by_num_triples": by_num,
    }

    eval_out_path = os.path.join(run_dir, "eval.json")
    with open(eval_out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("=== OVERALL ===")
    print(json.dumps(overall, indent=2, ensure_ascii=False))
    print("=== BY NUM TRIPLES ===")
    print(json.dumps(by_num, indent=2, ensure_ascii=False))
    print(f"Đã lưu báo cáo tại: {eval_out_path}")


if __name__ == "__main__":
    evaluate_llm(LLMConfig())