import os
import sys
import json
import time
from collections import defaultdict
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datasets import load_dataset
from src.models.pretrained.config import LLMConfig
from src.models.pretrained.lora_llm import (
    load_lora_for_inference,
    format_prompt,
    parse_json_triples,
    parse_linear_triples,
)


def _calc_prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_llm(cfg: LLMConfig):
    t0 = time.time()
    run_dir = os.path.join("runs", cfg.run_name)
    adapter_dir = os.path.join(run_dir, "best_adapter")

    model, tokenizer = load_lora_for_inference(cfg.model_name, adapter_dir, bf16=cfg.bf16)
    test_ds = load_dataset("json", data_files=cfg.test_file, split="train")

    prompts = [
        format_prompt(tokenizer, x["source"], target_serialized=None, output_format=cfg.output_format)
        for x in test_ds
    ]
    all_golds_raw = [x["target_serialized"] for x in test_ds]
    all_categories = [x.get("category", "unknown") for x in test_ds]
    all_preds_raw = []

    for i in tqdm(range(0, len(prompts), cfg.eval_batch_size), desc=f"Evaluating {cfg.run_name}"):
        batch = prompts[i : i + cfg.eval_batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                num_beams=cfg.num_beams,
                repetition_penalty=cfg.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for seq in outputs:
            pred = tokenizer.decode(seq[input_len:], skip_special_tokens=True).strip()
            all_preds_raw.append(pred)

    tot_tp = tot_fp = tot_fn = exact_cnt = malformed_cnt = 0
    cat_counts = defaultdict(lambda: [0, 0, 0])
    num_counts = defaultdict(lambda: [0, 0, 0])
    pred_records = []

    for idx, (item, pred_raw, gold_raw, cat) in enumerate(zip(test_ds, all_preds_raw, all_golds_raw, all_categories)):
        gold_set = set(parse_linear_triples(gold_raw))
        if cfg.output_format == "json":
            pred_set, is_malformed = parse_json_triples(pred_raw)
        else:
            pred_list = parse_linear_triples(pred_raw)
            pred_set = set(pred_list)
            is_malformed = (len(pred_set) == 0 and len(gold_set) > 0)

        if is_malformed:
            malformed_cnt += 1
        if pred_set == gold_set:
            exact_cnt += 1

        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

        cat_counts[cat][0] += tp
        cat_counts[cat][1] += fp
        cat_counts[cat][2] += fn

        n_key = str(len(gold_set))
        num_counts[n_key][0] += tp
        num_counts[n_key][1] += fp
        num_counts[n_key][2] += fn

        pred_records.append({
            "id": item.get("id", idx),
            "source": item["source"],
            "category": cat,
            "pred_raw": pred_raw,
            "pred_triples": sorted([list(t) for t in pred_set]),
            "gold_triples": sorted([list(t) for t in gold_set]),
            "is_malformed": is_malformed,
        })

    n_samples = len(test_ds)
    result = {
        "model_name": cfg.model_name,
        "output_format": cfg.output_format,
        "sort_triples": cfg.sort_triples,
        "repetition_penalty": cfg.repetition_penalty,
        "num_beams": cfg.num_beams,
        "eval_time_minutes": round((time.time() - t0) / 60, 2),
        "overall": {
            "micro": _calc_prf(tot_tp, tot_fp, tot_fn),
            "exact_set_accuracy": round(exact_cnt / n_samples, 4) if n_samples else 0.0,
            "malformed_rate": round(malformed_cnt / n_samples, 4) if n_samples else 0.0,
            "num_samples": n_samples,
        },
        "by_category": {k: _calc_prf(*v) for k, v in sorted(cat_counts.items())},
        "by_num_triples": {k: _calc_prf(*v) for k, v in sorted(num_counts.items(), key=lambda x: int(x[0]))},
    }

    eval_out_path = os.path.join(run_dir, "eval.json")
    with open(eval_out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    pred_out_path = os.path.join(run_dir, "predictions.jsonl")
    with open(pred_out_path, "w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("=== OVERALL ===")
    print(json.dumps(result["overall"], indent=2, ensure_ascii=False))
    print("=== BY NUM TRIPLES ===")
    print(json.dumps(result["by_num_triples"], indent=2, ensure_ascii=False))
    print(f"Đã lưu báo cáo tại: {eval_out_path}")
    print(f"Đã lưu dự đoán tại: {pred_out_path}")


if __name__ == "__main__":
    evaluate_llm(LLMConfig())