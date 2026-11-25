import os
import sys
import json
import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.data.dataset import Text2TriplesDataset, collate_fn
from src.models.transformer.model import Seq2SeqTransformer
from src.train.decode import greedy_decode, beam_search_decode
from src.train.evaluate import compute_metrics, evaluate_by_num_triples


def decode_until_eos(tokenizer: Tokenizer, token_ids: list[int], eos_id: int) -> str:
    """Cắt tại [EOS] đầu tiên và giữ nguyên token [SEP] khi decode."""
    if eos_id in token_ids:
        token_ids = token_ids[:token_ids.index(eos_id)]
    return tokenizer.decode(token_ids, skip_special_tokens=False).strip()


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model_cfg = {k: v for k, v in cfg.items() if k != "label_smoothing"}
    model = Seq2SeqTransformer(**model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def run_eval(ckpt_path: str, name: str, method: str = "greedy", beam_size: int = 5, lp: float = 0.6):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_path = "data/tokenizer/bpe_tokenizer.json"
    tokenizer = Tokenizer.from_file(tokenizer_path)
    eos_id = tokenizer.token_to_id("[EOS]")

    model, cfg = load_model(ckpt_path, device)
    test_ds = Text2TriplesDataset("data/processed/test.jsonl", tokenizer_path)
    test_loader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id=cfg["pad_id"]),
    )

    all_preds, all_golds = [], []
    for src, tgt in test_loader:
        src = src.to(device)
        if method == "greedy":
            out = greedy_decode(model, src, tokenizer, device=device)
            preds = [decode_until_eos(tokenizer, seq.tolist()[1:], eos_id) for seq in out]
        else:
            preds = []
            for i in range(src.size(0)):
                seqs = beam_search_decode(
                    model, src[i : i + 1], tokenizer,
                    beam_size=beam_size, length_penalty=lp, device=device
                )
                preds.append(decode_until_eos(tokenizer, seqs[0], eos_id))

        golds = [decode_until_eos(tokenizer, seq.tolist()[1:], eos_id) for seq in tgt]
        all_preds.extend(preds)
        all_golds.extend(golds)

    categories = [item.get("category", "unknown") for item in test_ds.data]
    num_triples = [item.get("num_triples", 0) for item in test_ds.data]

    overall = compute_metrics(all_preds, all_golds, categories=categories)
    by_num = evaluate_by_num_triples(all_preds, all_golds, num_triples)

    run_dir = os.path.dirname(ckpt_path)
    eval_path = os.path.join(run_dir, "eval.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model_name": name, "decode_method": method, "overall": overall, "by_num_triples": by_num},
            f, indent=2, ensure_ascii=False,
        )

    # Lưu kèm file predictions.jsonl để dựng Knowledge Graph
    pred_path = os.path.join(run_dir, "predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as f:
        for item, pred, gold in zip(test_ds.data, all_preds, all_golds):
            f.write(json.dumps({
                "source": item["source"],
                "category": item.get("category", "unknown"),
                "pred_serialized": pred,
                "gold_serialized": gold,
            }, ensure_ascii=False) + "\n")

    print(f"\n===== {name} ({method}) =====")
    print(f"Micro F1: {overall['micro_f1']:.4f} | P: {overall['precision']:.4f} | R: {overall['recall']:.4f}")
    print(f"Macro F1: {overall['macro_f1']:.4f} | Exact-Set: {overall['exact_set_acc']:.4f} | Unparsable: {overall['unparsable_rate']:.4f}")
    print(
        f"By Triples: 1={by_num.get('1', {}).get('f1', 0):.4f}, "
        f"2={by_num.get('2', {}).get('f1', 0):.4f}, "
        f">=3={by_num.get('>=3', {}).get('f1', 0):.4f}"
    )
    print(f"Đã lưu báo cáo tại: {eval_path}")
    return overall, by_num


if __name__ == "__main__":
    summary_eval = {}
    for name in ["baseline", "pre_ln", "pre_ln_swiglu", "full"]:
        ckpt = f"runs/{name}/best.pt"
        if not os.path.exists(ckpt):
            print(f"Skip {name} (không tìm thấy {ckpt})")
            continue
        overall, by_num = run_eval(ckpt, name, method="greedy")
        summary_eval[name] = {
            "micro_f1": overall["micro_f1"],
            "precision": overall["precision"],
            "recall": overall["recall"],
            "macro_f1": overall["macro_f1"],
            "exact_set_acc": overall["exact_set_acc"],
            "unparsable_rate": overall["unparsable_rate"],
        }

    with open("runs/eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_eval, f, indent=2, ensure_ascii=False)