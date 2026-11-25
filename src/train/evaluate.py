def parse_triples(text: str):
    """
    Parse output text thành set các bộ ba (s, p, o) đã chuẩn hóa.
    Hỗ trợ format "S | P | O [SEP] S | P | O ..."
    """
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


def compute_metrics(preds, golds, categories=None):
    """
    Tính Micro P/R/F1, Macro F1, Exact-set Accuracy, tỷ lệ Unparsable (<= 1.0)
    và thống kê theo từng category (nếu có).
    """
    tp = fp = fn = 0
    exact_matches = 0
    total_unparsable = 0
    total_pred_triples = 0
    f1_per_sentence = []
    cat_stats = {}

    if categories is None:
        categories = [None] * len(preds)

    for pred_text, gold_text, cat in zip(preds, golds, categories):
        pred_set, unp = parse_triples(pred_text)
        gold_set, _ = parse_triples(gold_text)

        total_unparsable += unp
        total_pred_triples += len(pred_set)

        tp_s = len(pred_set & gold_set)
        fp_s = len(pred_set - gold_set)
        fn_s = len(gold_set - pred_set)

        tp += tp_s
        fp += fp_s
        fn += fn_s

        if pred_set == gold_set:
            exact_matches += 1

        p_s = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        r_s = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        f1_s = 2 * p_s * r_s / (p_s + r_s) if (p_s + r_s) > 0 else 0.0
        f1_per_sentence.append(f1_s)

        if cat is not None:
            cat_stats.setdefault(cat, {"tp": 0, "fp": 0, "fn": 0})
            cat_stats[cat]["tp"] += tp_s
            cat_stats[cat]["fp"] += fp_s
            cat_stats[cat]["fn"] += fn_s

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    macro_f1 = sum(f1_per_sentence) / len(f1_per_sentence) if f1_per_sentence else 0.0
    exact_acc = exact_matches / len(preds) if preds else 0.0
    total_segments = total_pred_triples + total_unparsable
    unp_rate = total_unparsable / max(1, total_segments)

    result = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "micro_f1": f1,
        "macro_f1": macro_f1,
        "exact_set_acc": exact_acc,
        "unparsable_rate": unp_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }

    if cat_stats:
        by_category = {}
        for cat, st in cat_stats.items():
            p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) > 0 else 0.0
            r = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            by_category[cat] = {"f1": f, "p": p, "r": r}
        result["by_category"] = by_category

    return result


def evaluate_by_num_triples(preds, golds, num_triples_list):
    """Phân tích theo số bộ ba/văn bản (1, 2, >=3)."""
    buckets = {"1": ([], []), "2": ([], []), ">=3": ([], [])}
    for p, g, n in zip(preds, golds, num_triples_list):
        if n == 1:
            buckets["1"][0].append(p)
            buckets["1"][1].append(g)
        elif n == 2:
            buckets["2"][0].append(p)
            buckets["2"][1].append(g)
        else:
            buckets[">=3"][0].append(p)
            buckets[">=3"][1].append(g)
    return {k: compute_metrics(*v) for k, v in buckets.items() if v[0]}