import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# --- 1. Biểu đồ 1: So sánh F1 Trước & Sau Hậu xử lý (19 Domain) ---
categories = [
    "MusicalWork", "CelestialBody", "Film", "WrittenWork", "Artist",
    "Scientist", "City", "MeanOfTransportation", "Athlete", "University",
    "Airport", "Politician", "Building", "SportsTeam", "Astronaut",
    "Monument", "ComicsCharacter", "Food", "Company"
]
f1_before = [
    0.0513, 0.0623, 0.2107, 0.2500, 0.3412,
    0.3839, 0.3951, 0.5147, 0.5658, 0.7747,
    0.7887, 0.8365, 0.8489, 0.8759, 0.8767,
    0.9161, 0.9245, 0.9403, 0.9471
]
f1_after = [
    0.0547, 0.0623, 0.2270, 0.2500, 0.3412,
    0.4098, 0.3951, 0.5147, 0.5658, 0.7747,
    0.7887, 0.8365, 0.8489, 0.8759, 0.8767,
    0.9161, 0.9245, 0.9403, 0.9421
]

y = np.arange(len(categories))
height = 0.38

plt.figure(figsize=(10, 7.5), dpi=300)
bars1 = plt.barh(y - height/2, f1_before, height, label="Before Post-Processing (0.4863)", color="#90CAF9", edgecolor="#1565C0", linewidth=0.5)
bars2 = plt.barh(y + height/2, f1_after, height, label="After Post-Processing (0.4922)", color="#1E88E5", edgecolor="#0D47A1", linewidth=0.5)

# Ghi chú delta cho các domain có thay đổi
for i, (b, a) in enumerate(zip(f1_before, f1_after)):
    diff = a - b
    if abs(diff) > 1e-4:
        color = "#2E7D32" if diff > 0 else "#C62828"
        plt.text(max(b, a) + 0.01, y[i], f"{diff:+.4f}", va="center", fontsize=8, fontweight="bold", color=color)

plt.yticks(y, categories, fontsize=9)
plt.xlabel("Micro-F1 Score", fontsize=10, fontweight="bold")
plt.title("Qwen2.5-1.5B (LoRA): Per-Domain F1 Before vs. After Post-Processing", fontsize=12, fontweight="bold", pad=10)
plt.xlim(0, 1.08)
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.legend(loc="lower right", frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig("figures/5_qwen_postprocess_domains.png", bbox_inches="tight")
plt.close()

# --- 2. Biểu đồ 2: Tiến trình cải tiến từ Nhánh 1 -> Nhánh 2 ---
stages = [
    "Pre-LN + SwiGLU\n(Best Custom)",
    "Qwen2.5-1.5B\n(LoRA Init)",
    "Qwen2.5-1.5B\n(Full Checkpoint)",
    "Qwen2.5-1.5B\n(Full + Post-Proc)"
]
scores = [26.28, 39.13, 48.63, 49.22]
colors = ["#90A4AE", "#64B5F6", "#1E88E5", "#1565C0"]

plt.figure(figsize=(8, 4.8), dpi=300)
bars = plt.bar(stages, scores, color=colors, width=0.58, edgecolor="#0D47A1", linewidth=0.8)

for bar, val in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, val + 1.0, f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.ylabel("Micro-F1 (%)", fontsize=10, fontweight="bold")
plt.title("Micro-F1 Progression Across Modeling Paradigms", fontsize=12, fontweight="bold", pad=10)
plt.ylim(0, 58)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/6_branch2_progression.png", bbox_inches="tight")
plt.close()

print("Da xuat 2 anh thanh cong vao thu muc figures/!")