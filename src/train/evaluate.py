import re
import json
from collections import Counter

def parse_triples(text):
    """
    Parse output text thành set các bộ ba (s, p, o) đã chuẩn hóa.
    Hỗ trợ format "S | P | O [SEP] S | P | O ..."
    """
    # Bỏ các token đặc biệt
    text = text.replace("[EOS]", "").replace("[BOS]", "").replace("[PAD]", "")
    parts = text.split("[SEP]")
    triples = set()
    unparsable = 0
    for p in parts:
        p = p.strip()
        if not p:
            continue
        segs = [s.strip() for s in p.split("|")]
        if len(segs) == 3 and all(segs):
            s, pred, o = segs
            triples.add((s.lower(), pred.lower(), o.lower()))
        else:
            unparsable += 1
    return triples, unparsable


def compute_metrics(preds, golds):
    """
    preds, golds: list các câu text (mỗi câu chứa nhiều bộ ba).
    Trả về Micro P/R/F1 (FULL TRIPLE), Exact-set Accuracy, tỷ lệ unparsable.
    """
    tp = fp = fn = 0
    exact_matches = 0
    total_unparsable = 0
    total_pred_triples = 0

    for pred_text, gold_text in zip(preds, golds):
        pred_set, unp = parse_triples(pred_text)
        gold_set, _ = parse_triples(gold_text)
        total_unparsable += unp
        total_pred_triples += len(pred_set)

        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

        if pred_set == gold_set:
            exact_matches += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    exact_acc = exact_matches / len(preds) if preds else 0.0
    unp_rate = total_unparsable / max(1, total_pred_triples)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_set_acc": exact_acc,
        "unparsable_rate": unp_rate,
        "tp": tp, "fp": fp, "fn": fn,
    }


def evaluate_by_num_triples(preds, golds, num_triples_list):
    """Phân tích theo số bộ ba/văn bản (1, 2, ≥3)."""
    buckets = {"1": ([], []), "2": ([], []), "≥3": ([], [])}
    for p, g, n in zip(preds, golds, num_triples_list):
        if n == 1:
            buckets["1"][0].append(p); buckets["1"][1].append(g)
        elif n == 2:
            buckets["2"][0].append(p); buckets["2"][1].append(g)
        else:
            buckets["≥3"][0].append(p); buckets["≥3"][1].append(g)
    return {k: compute_metrics(*v) for k, v in buckets.items() if v[0]}