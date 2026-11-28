import os
import json
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"

# ==========================================
# BIỂU ĐỒ 1: ĐƯỜNG CONG VALIDATION LOSS (4 MÔ HÌNH TRANSFORMER)
# ==========================================
transformer_models = {
    "baseline": ("Baseline (Post-LN)", "#D9534F", "--"),
    "pre_ln": ("Pre-LN", "#2B5B84", "-"),
    "pre_ln_swiglu": ("Pre-LN + SwiGLU", "#2CA02C", "-"),
    "full": ("Full Custom Transformer", "#FF7F0E", "-."),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

for key, (label, color, style) in transformer_models.items():
    log_path = os.path.join("runs", key, "log.json")
    if not os.path.exists(log_path):
        continue
    with open(log_path, "r", encoding="utf-8") as f:
        logs = json.load(f)

    # Xử lý linh hoạt cấu trúc log.json (list of dicts hoặc dict of lists)
    if isinstance(logs, list):
        epochs = [x.get("epoch", i + 1) for i, x in enumerate(logs)]
        train_loss = [x.get("train_loss") for x in logs]
        val_loss = [x.get("val_loss") for x in logs]
    else:
        val_loss = logs.get("val_loss", [])
        train_loss = logs.get("train_loss", [])
        epochs = list(range(1, len(val_loss) + 1))

    if train_loss and train_loss[0] is not None:
        ax1.plot(epochs, train_loss, label=label, color=color, linestyle=style, linewidth=2)
    if val_loss and val_loss[0] is not None:
        ax2.plot(epochs, val_loss, label=label, color=color, linestyle=style, linewidth=2)

ax1.set_title("Training Loss qua các Epoch", fontsize=12, fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend()

ax2.set_title("Validation Loss qua các Epoch", fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend()

plt.tight_layout()
plt.savefig("figures/1_loss_curves.png", dpi=300)
plt.close()

# ==========================================
# BIỂU ĐỒ 2: SO SÁNH HIỆU NĂNG TỔNG THỂ 5 MÔ HÌNH
# ==========================================
model_keys = ["baseline", "pre_ln", "pre_ln_swiglu", "full", "qwen2.5_1.5b_lora"]
model_labels = ["Baseline\n(Post-LN)", "Pre-LN", "Pre-LN\n+ SwiGLU", "Full\nTransformer", "Qwen2.5-1.5B\n(LoRA)"]

micro_f1, exact_acc, unparsable = [], [], []

for m in model_keys:
    with open(os.path.join("runs", m, "eval.json"), "r", encoding="utf-8") as f:
        ov = json.load(f)["overall"]
    micro_f1.append(ov["micro_f1"] * 100)
    exact_acc.append(ov["exact_set_acc"] * 100)
    unparsable.append(ov["unparsable_rate"] * 100)

x = np.arange(len(model_labels))
width = 0.26

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
b1 = ax.bar(x - width, micro_f1, width, label="Micro-F1 (%)", color="#2B5B84")
b2 = ax.bar(x, exact_acc, width, label="Exact Set Accuracy (%)", color="#2CA02C")
b3 = ax.bar(x + width, unparsable, width, label="Lỗi cú pháp - Unparsable (%)", color="#D9534F")

ax.set_title("So sánh hiệu năng trích xuất Knowledge Graph trên 5 kiến trúc", fontsize=13, fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(model_labels, fontsize=10)
ax.set_ylabel("Tỷ lệ (%)")
ax.set_ylim(0, max(max(micro_f1), max(unparsable)) + 8)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend()

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/2_model_comparison.png", dpi=300)
plt.close()

# ==========================================
# BIỂU ĐỒ 3: PHÂN TÍCH THEO ĐỘ PHỨC TẠP CÂU (1, 2, >=3 TRIPLES)
# ==========================================
groups = ["1", "2", ">=3"]
group_labels = ["Câu 1 Triple", "Câu 2 Triples", "Câu ≥ 3 Triples"]

with open("runs/pre_ln_swiglu/eval.json", "r", encoding="utf-8") as f:
    swiglu_by_num = json.load(f)["by_num_triples"]
with open("runs/qwen2.5_1.5b_lora/eval.json", "r", encoding="utf-8") as f:
    qwen_by_num = json.load(f)["by_num_triples"]

f1_swiglu = [swiglu_by_num[g]["micro_f1"] * 100 for g in groups]
f1_qwen = [qwen_by_num[g]["micro_f1"] * 100 for g in groups]
acc_qwen = [qwen_by_num[g]["exact_set_acc"] * 100 for g in groups]

x = np.arange(len(group_labels))
width = 0.26

fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
r1 = ax.bar(x - width, f1_swiglu, width, label="Pre-LN + SwiGLU (Micro-F1)", color="#7F9EB2")
r2 = ax.bar(x, f1_qwen, width, label="Qwen2.5-1.5B LoRA (Micro-F1)", color="#1F77B4")
r3 = ax.bar(x + width, acc_qwen, width, label="Qwen2.5-1.5B LoRA (Exact Set Acc)", color="#FF7F0E")

ax.set_title("Hiệu năng theo số lượng bộ ba (Triples) trong câu", fontsize=12.5, fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(group_labels, fontsize=10.5)
ax.set_ylabel("Tỷ lệ (%)")
ax.set_ylim(0, 50)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend()

for bars in [r1, r2, r3]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/3_by_num_triples.png", dpi=300)
plt.close()

print("Đã xuất xong 3 biểu đồ tại thư mục figures/!")