# Text-to-Knowledge-Graph Extraction: So sánh Kiến trúc Transformer & Fine-tuning LLM (LoRA)

Hệ thống trích xuất tự động các bộ ba tri thức `(head | relation | tail)` từ văn bản phi cấu trúc và hợp nhất thành đồ thị tri thức hoàn chỉnh (Knowledge Graph). Dự án thực nghiệm và đối chiếu toàn diện trên bộ dữ liệu **WebNLG** giữa **4 biến thể kiến trúc Transformer huấn luyện từ đầu (From-Scratch)** và **mô hình ngôn ngữ lớn tiền huấn luyện (Qwen2.5-1.5B tinh chỉnh bằng LoRA)**.

---

## 1. Tổng quan bài toán & Phương pháp

Bài toán được mô hình hóa dưới dạng **Sequence-to-Sequence**, chuyển đổi trực tiếp câu văn bản đầu vào thành chuỗi các bộ ba tri thức được tuần tự hóa theo định dạng chuẩn:

```text
(head_1 | relation_1 | tail_1) [SEP] (head_2 | relation_2 | tail_2)
```

### Các kiến trúc thử nghiệm
1. **Baseline (Post-LN Transformer):** Kiến trúc Encoder-Decoder truyền thống đặt `LayerNorm` sau kết nối dư (residual connection).
2. **Pre-LN Transformer:** Đưa `LayerNorm` vào bên trong nhánh dư nhằm ổn định luồng gradient khi huấn luyện từ đầu.
3. **Pre-LN + SwiGLU:** Kết hợp `Pre-LN` với hàm kích hoạt cổng nhân `SwiGLU` thay thế cho `FFN (ReLU)` truyền thống.
4. **Full Custom Transformer:** Tích hợp đầy đủ các cải tiến kiến trúc (Pre-Norm, SwiGLU, tối ưu lịch trình học).
5. **Qwen2.5-1.5B (LoRA):** Tinh chỉnh mô hình ngôn ngữ lớn tiền huấn luyện bằng kỹ thuật **Low-Rank Adaptation (LoRA)** — chỉ cập nhật **1.18%** tổng số tham số.

---

## 2. Kết quả thực nghiệm (Benchmark)

Tất cả mô hình được đánh giá trên tập kiểm thử (Test set) theo tiêu chí **Exact Match** ở cấp độ bộ ba `(head | relation | tail)`:

| Mô hình | Phương pháp | Best Val Loss | Precision | Recall | Micro-F1 | Macro-F1 | Exact Set Acc | Unparsable Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Post-LN (From-scratch) | 2.9519 | 0.03% | 0.02% | 0.02% | 0.03% | 0.00% | 42.61% |
| **Pre-LN** | Pre-LN (From-scratch) | 0.2675 | 25.54% | 26.69% | 26.11% | 22.42% | 7.25% | 1.03% |
| **Pre-LN + SwiGLU** | Pre-LN + SwiGLU (From-scratch) | 0.2771 | 25.92% | 26.64% | 26.28% | 22.08% | 6.07% | **0.28%** |
| **Full Custom** | Custom Transformer cải tiến | **0.2648** | 24.35% | 26.84% | 25.53% | 21.92% | 6.35% | 0.50% |
| **Qwen2.5-1.5B (LoRA)** | Pre-trained LLM (1.18% params) | — | **36.16%** | **42.63%** | **39.13%** | **38.92%** | **23.16%** | 2.00% |

### Phân tích trực quan

#### 2.1. Tính ổn định hội tụ (Post-LN vs. Pre-LN)
Kiến trúc `Baseline (Post-LN)` gặp hiện tượng bất ổn định gradient và phân kỳ Validation Loss (>8.2), dẫn đến dừng sớm tại epoch 7. Ngược lại, các biến thể `Pre-LN` hội tụ mượt mà về vùng `0.265 – 0.277` và giảm tỷ lệ lỗi cú pháp xuống dưới `1%`.

![Training and Validation Loss](figures/1_loss_curves.png)

#### 2.2. Đối chiếu hiệu năng 5 mô hình
`Qwen2.5-1.5B (LoRA)` vượt trội hoàn toàn nhóm huấn luyện từ đầu, đạt **39.13% Micro-F1** (+12.85 điểm phần trăm so với mô hình tự huấn luyện tốt nhất) và nâng **Exact Set Accuracy** lên gấp hơn 3 lần (**23.16%**).

![Model Comparison](figures/2_model_comparison.png)

#### 2.3. Phân rã hiệu năng theo độ phức tạp câu & nhóm chủ đề
- **Theo số lượng bộ ba trong câu:** Hiệu năng Micro-F1 tăng dần từ câu đơn (`1 triple`: 22.3%) lên câu phức (`>= 3 triples`: 40.8%), trong khi tỷ lệ khớp tuyệt đối cả tập hợp (`Exact Set Acc`) giảm ở câu dài do độ phức tạp tổ hợp.
- **Theo miền chủ đề:** Nhóm mô hình tự huấn luyện đạt kết quả rất cao ở các chủ đề có khuôn mẫu cố định (`Monument`: 86.5%, `Company`: 78.4%, `Politician`: 78.2%), nhưng gặp hạn chế ở các chủ đề thực thể mở (`City`, `CelestialBody`, `Film`).

| Hiệu năng theo số lượng Triples | Hiệu năng F1 theo 19 nhóm chủ đề |
| :---: | :---: |
| ![By Num Triples](figures/3_by_num_triples.png) | ![By Category](figures/4_category_f1.png) |

---

## 3. Đồ thị tri thức trực quan hóa (Knowledge Graph Output)

Các bộ ba hợp lệ sau khi trích xuất được bộ phân tích cú pháp hợp nhất các thực thể trùng lặp và xuất ra định dạng chuẩn `.json`, `.graphml` cùng biểu diễn trực quan. Hình dưới minh họa đồ thị con liên thông xoay quanh thực thể trung tâm **`"United States"`**:

![Constructed Knowledge Graph](runs/kg_output/knowledge_graph.png)

---

## 4. Cấu trúc thư mục dự án

```text
├── src/                        # Mã nguồn chính của hệ thống
│   ├── models/                 # Kiến trúc Custom Transformer (Positional, Attention, SwiGLU)
│   ├── train/                  # Pipeline huấn luyện, decode & đánh giá Transformer
│   ├── training/               # Pipeline fine-tuning & đánh giá Qwen2.5-1.5B (LoRA)
│   ├── utils/                  # Bộ phân tích cú pháp (Triple Parser) & xử lý đồ thị
│   └── config.py               # Cấu hình siêu tham số (Hyperparameters)
├── tests/                      # Unit tests kiểm tra parser và luồng dữ liệu
├── figures/                    # Biểu đồ phân tích hiệu năng & hội tụ (300 DPI)
│   ├── 1_loss_curves.png
│   ├── 2_model_comparison.png
│   ├── 3_by_num_triples.png
│   └── 4_category_f1.png
├── runs/                       # Nhật ký huấn luyện, kết quả đánh giá & KG output
│   ├── baseline/
│   ├── pre_ln/
│   ├── pre_ln_swiglu/
│   ├── full/
│   ├── qwen2.5_1.5b_lora/
│   └── kg_output/              # knowledge_graph.png, .json, .graphml
├── plot_results.py             # Script vẽ biểu đồ so sánh 5 mô hình
├── extra_report_assets.py      # Script vẽ biểu đồ chủ đề & trích xuất case study
├── requirements.txt            # Danh sách thư viện phụ thuộc
└── README.md
```

---

## 5. Hướng dẫn cài đặt & Tái tạo kết quả

1. **Cài đặt môi trường & thư viện:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Huấn luyện & Đánh giá mô hình:**
   ```bash
   # Huấn luyện và đánh giá nhóm Custom Transformer
   python -m src.train.train
   python -m src.train.infer_eval

   # Fine-tuning và đánh giá Qwen2.5-1.5B (LoRA)
   python -m src.training.train_llm
   python -m src.training.eval_llm
   ```

3. **Xuất lại toàn bộ biểu đồ từ kết quả đánh giá (`runs/`):**
   ```bash
   python plot_results.py
   python extra_report_assets.py
   ```