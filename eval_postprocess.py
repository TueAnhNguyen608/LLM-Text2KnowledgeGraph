import json
from collections import defaultdict
from src.kg.build_kg import normalize_relation, normalize_value

PRED_FILE = "runs/qwen_full/predictions.jsonl"

def calc(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1

def eval_all(rows, postprocess=False):
    tot = [0, 0, 0]
    by_cat = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        cat = row.get("category", "Unknown")
        gold = {tuple(x) for x in row.get("gold_triples", []) if isinstance(x, list) and len(x) == 3}
        preds = []
        for t in row.get("pred_triples", []):
            if isinstance(t, list) and len(t) == 3:
                if postprocess:
                    t = [normalize_value(t[0]), normalize_relation(t[1]), normalize_value(t[2])]
                preds.append(tuple(t))
        pred = set(preds)
        tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
        for i, v in enumerate((tp, fp, fn)):
            tot[i] += v
            by_cat[cat][i] += v
    return calc(*tot), by_cat

with open(PRED_FILE, "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

b, cat_b = eval_all(rows, postprocess=False)
a, cat_a = eval_all(rows, postprocess=True)

print(f"Truoc hau xu ly: P={b[0]:.4f} | R={b[1]:.4f} | F1={b[2]:.4f}")
print(f"Sau hau xu ly  : P={a[0]:.4f} | R={a[1]:.4f} | F1={a[2]:.4f}")
print(f"Delta F1       : {a[2] - b[2]:+.4f}\n")
print(f"{'Category':<18} {'F1 Truoc':>9} {'F1 Sau':>9} {'Delta':>9}")
print("-" * 48)
for cat in sorted(cat_b, key=lambda c: calc(*cat_a[c])[2]):
    fb, fa = calc(*cat_b[cat])[2], calc(*cat_a[cat])[2]
    print(f"{cat:<18} {fb:>9.4f} {fa:>9.4f} {fa-fb:>+9.4f}")