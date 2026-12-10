# Text-to-Knowledge-Graph Extraction: A Comparative Study of Custom Transformer Architectures and LoRA-Tuned LLMs

An automated system for extracting structured semantic triples `(head | relation | tail)` from unstructured natural language text and merging them into a unified Knowledge Graph (KG). This repository presents a comprehensive empirical comparison on the **WebNLG+ 2020** benchmark across **four from-scratch custom Transformer variants** and a **parameter-efficient fine-tuned Large Language Model (`Qwen2.5-1.5B` with LoRA)**.

---

## 1. Problem Formulation & Methodology

The task is formulated as an end-to-end **Sequence-to-Sequence** generation problem, mapping input text directly into linearized triple sequences formatted as:

```text
(head_1 | relation_1 | tail_1) [SEP] (head_2 | relation_2 | tail_2)
```

### Evaluated Architectures
1. **Baseline (Post-LN Transformer):** Standard Encoder–Decoder Transformer placing `LayerNorm` after residual additions.
2. **Pre-LN Transformer:** Relocates `LayerNorm` inside the residual branch to preserve an identity gradient path during from-scratch training.
3. **Pre-LN + SwiGLU:** Combines `Pre-LN` with gated `SwiGLU` feed-forward layers in place of standard `FFN (ReLU)`.
4. **Full Custom Transformer:** Integrates all architectural refinements (Pre-Norm, SwiGLU, and optimized training schedules).
5. **Qwen2.5-1.5B (LoRA):** Supervised Fine-Tuning (SFT) of a pre-trained LLM using **Low-Rank Adaptation (LoRA)** — updating only **1.18%** of total parameters.

---

## 2. Experimental Results (Benchmark)

All models are evaluated on the test set using strict **Exact Match** at the full triple level `(head | relation | tail)`:

| Model | Paradigm | Best Val Loss | Precision | Recall | Micro-F1 | Macro-F1 | Exact Set Acc | Unparsable Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Post-LN (From-scratch) | 2.9519 | 0.03% | 0.02% | 0.02% | 0.03% | 0.00% | 42.61% |
| **Pre-LN** | Pre-LN (From-scratch) | 0.2675 | 25.54% | 26.69% | 26.11% | 22.42% | 7.25% | 1.03% |
| **Pre-LN + SwiGLU** | Pre-LN + SwiGLU (From-scratch) | 0.2771 | 25.92% | 26.64% | 26.28% | 22.08% | 6.07% | **0.28%** |
| **Full Custom** | Improved Custom Transformer | **0.2648** | 24.35% | 26.84% | 25.53% | 21.92% | 6.35% | 0.50% |
| **Qwen2.5-1.5B (LoRA)** | Pre-trained LLM (1.18% params) | — | **36.16%** | **42.63%** | **39.13%** | **38.92%** | **23.16%** | 2.00% |

### Visual Analysis

#### 2.1. Convergence Stability (Post-LN vs. Pre-LN)
The `Baseline (Post-LN)` architecture suffers from severe gradient instability and validation loss divergence (>8.2), triggering early stopping at epoch 7. In contrast, all `Pre-LN` variants converge smoothly to `0.265 – 0.277` and reduce syntax errors below `1%`.

![Training and Validation Loss](figures/1_loss_curves.png)

#### 2.2. Performance Comparison Across Five Architectures
`Qwen2.5-1.5B (LoRA)` substantially outperforms the from-scratch models, achieving **39.13% Micro-F1** (+12.85 percentage points over the best from-scratch variant) and more than tripling **Exact Set Accuracy** (**23.16%**).

![Model Comparison](figures/2_model_comparison.png)

#### 2.3. Performance Breakdown by Sentence Complexity & Semantic Domain
- **By Number of Triples per Sentence:** Micro-F1 increases from single-triple sentences (`1 triple`: 22.3%) to dense multi-triple sentences (`>= 3 triples`: 40.8%), whereas strict `Exact Set Accuracy` decreases on longer sentences due to combinatorial exact-match constraints.
- **By Semantic Domain:** From-scratch models excel on template-driven categories (`Monument`: 86.5%, `Company`: 78.4%, `Politician`: 78.2%), while struggling with open-domain entities (`City`, `CelestialBody`, `Film`).

| Performance by Number of Triples | F1-Score Across 19 WebNLG Domains |
| :---: | :---: |
| ![By Num Triples](figures/3_by_num_triples.png) | ![By Category](figures/4_category_f1.png) |

---

## 3. Knowledge Graph Visualization

Valid parsed triples are deduplicated, merged across shared entity nodes via a deterministic parser, and exported into `.json`, `.graphml`, and visual graph formats. The figure below illustrates the connected subgraph centered around the hub entity **`"United States"`**:

![Constructed Knowledge Graph](runs/kg_output/knowledge_graph.png)

---

## 4. Repository Structure

```text
├── src/                        # Core source code
│   ├── models/                 # Custom Transformer modules (Positional, Attention, SwiGLU)
│   ├── train/                  # Training, decoding & evaluation pipeline for Custom Transformers
│   ├── training/               # SFT & evaluation pipeline for Qwen2.5-1.5B (LoRA)
│   ├── utils/                  # Deterministic Triple Parser & graph merging utilities
│   └── config.py               # Hyperparameter configurations
├── tests/                      # Unit tests for parser and data pipelines
├── figures/                    # High-resolution convergence & benchmark plots (300 DPI)
│   ├── 1_loss_curves.png
│   ├── 2_model_comparison.png
│   ├── 3_by_num_triples.png
│   └── 4_category_f1.png
├── runs/                       # Training logs, evaluation metrics & KG artifacts
│   ├── baseline/
│   ├── pre_ln/
│   ├── pre_ln_swiglu/
│   ├── full/
│   ├── qwen2.5_1.5b_lora/
│   └── kg_output/              # knowledge_graph.png, .json, .graphml
├── plot_results.py             # Script to generate 5-model benchmark plots
├── extra_report_assets.py      # Script to generate domain F1 plots & qualitative case studies
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 5. Installation & Reproducibility

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train & Evaluate Models:**
   ```bash
   # Train and evaluate from-scratch Custom Transformers
   python -m src.train.train
   python -m src.train.infer_eval

   # Fine-tune and evaluate Qwen2.5-1.5B (LoRA)
   python -m src.training.train_llm
   python -m src.training.eval_llm
   ```

3. **Regenerate Benchmark Figures from Evaluation Logs (`runs/`):**
   ```bash
   python plot_results.py
   python extra_report_assets.py
   ```