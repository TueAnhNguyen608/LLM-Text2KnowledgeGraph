import json
import matplotlib.pyplot as plt

# 1. Vẽ biểu đồ ngang 19 chủ đề từ runs/pre_ln/eval.json
with open("runs/pre_ln/eval.json", "r", encoding="utf-8") as f:
    by_cat = json.load(f)["overall"]["by_category"]

sorted_cats = sorted(by_cat.items(), key=lambda x: x[1]["f1"] * 100)
names = [k for k, _ in sorted_cats]
scores = [v["f1"] * 100 for _, v in sorted_cats]
colors = ["#2B5B84" if s >= 50 else ("#6BAED6" if s > 5 else "#D9534F") for s in scores]

plt.figure(figsize=(10, 6.2), dpi=300)
bars = plt.barh(names, scores, color=colors, height=0.68)
plt.xlabel("F1-Score (%)", fontsize=10.5)
plt.title("Hiệu năng F1 theo từng nhóm chủ đề (Mô hình Pre-LN)", fontsize=12.5, fontweight="bold", pad=10)
plt.xlim(0, 98)
plt.grid(axis="x", linestyle=":", alpha=0.6)

for bar in bars:
    w = bar.get_width()
    plt.annotate(f"{w:.1f}%", xy=(w, bar.get_y() + bar.get_height() / 2),
                 xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/4_category_f1.png", dpi=300)
plt.close()
print("Đã lưu biểu đồ chủ đề tại: figures/4_category_f1.png\n")

# 2. Trích 3 ví dụ mẫu từ runs/pre_ln/predictions.jsonl để làm bảng Case Study
print("=== 3 VÍ DỤ TRÍCH XUẤT TỪ PREDICTIONS.JSONL ===")
with open("runs/pre_ln/predictions.jsonl", "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        if idx in [0, 5, 12]:
            item = json.loads(line)
            print(f"\n[Mẫu {idx+1}]")
            for k, v in item.items():
                print(f"  {k}: {v}")