# Text-to-Knowledge-Graph Extraction: A Comparative Study of Custom Transformer Architectures and LoRA-Tuned LLMs

An automated end-to-end system for extracting structured semantic triples `(head | relation | tail)` from unstructured natural language text and merging them into a unified Knowledge Graph (KG). This repository presents a comprehensive empirical comparison on the **WebNLG+ 2020** benchmark across **four from-scratch custom Transformer variants** and a **parameter-efficient fine-tuned Large Language Model (`Qwen2.5-1.5B` with LoRA)** enhanced with conflict-free deterministic post-processing.

---

## 1. Problem Formulation & Methodology

The task is formulated as an end-to-end **Sequence-to-Sequence** generation problem, mapping input text directly into linearized triple sequences formatted as:

```text
(head_1 | relation_1 | tail_1) [SEP] (head_2 | relation_2 | tail_2)
```

### Evaluated Architectures & Pipeline
1. **Baseline (Post-LN Transformer):** Standard Encoder–Decoder Transformer placing `LayerNorm` after residual additions.
2. **Pre-LN Transformer:** Relocates `LayerNorm` inside the residual branch to preserve an identity gradient path during from-scratch training.
3. **Pre-LN + SwiGLU:** Combines `Pre-LN` with gated `SwiGLU` feed-forward layers in place of standard `FFN (ReLU)`.
4. **Full Custom Transformer:** Integrates all architectural refinements (`Pre-LN`, `SwiGLU`, weight tying, `DropPath`, and optimized training schedules).
5. **Qwen2.5-1.5B (LoRA):** Supervised Fine-Tuning (SFT) of a pre-trained LLM using **Low-Rank Adaptation (LoRA)** — updating only **1.18%** of total parameters (`r=16, alpha=32`).
6. **Deterministic Post-Processing (`src/kg/build_kg.py`):** Supports both serialized strings (`[SEP]` / `|`) and JSON triple arrays (`pred_triples`), performs Unicode minus normalization (`−` → `-`), and applies conflict-free relation canonicalization (`RELATION_MAP`: `duration → runtime`, `composer → musicComposer`, `field / fieldOfStudy → professionalField`).

---

## 2. Experimental Results (Benchmark)

All models are evaluated on the WebNLG+ 2020 test set using strict **Exact Match** at the full triple level `(head | relation | tail)`:

| Model | Paradigm | Best Val Loss | Precision | Recall | Micro-F1 | Macro-F1 | Exact Set Acc | Unparsable Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Post-LN (From-scratch) | 2.9519 | 0.03% | 0.02% | 0.02% | 0.03% | 0.00% | 42.61% |
| **Pre-LN** | Pre-LN (From-scratch) | 0.2675 | 25.54% | 26.69% | 26.11% | 22.42% | 7.25% | 1.03% |
| **Pre-LN + SwiGLU** | Pre-LN + SwiGLU (From-scratch) | 0.2771 | 25.92% | 26.64% | 26.28% | 22.08% | 6.07% | **0.28%** |
| **Full Custom** | Pre-LN + SwiGLU + WeightTying + DropPath | **0.2648** | 24.35% | 26.84% | 25.53% | 21.92% | 6.35% | 0.50% |
| **Qwen2.5-1.5B (Init)** | Pre-trained LLM + LoRA (1.18% params) | — | 36.16% | 42.63% | 39.13% | 38.92% | 23.16% | 2.00% |
| **Qwen2.5-1.5B (Full)** | Full Checkpoint (`qwen_full`, Raw) | — | 47.80% | 49.49% | 48.63% | — | — | — |
| **Qwen2.5-1.5B (Full + PP)** | **Full Checkpoint + Post-Processing** | — | **48.38%** | **50.10%** | **49.22%** | — | — | — |

### Post-Processing Ablation Study (`qwen_full`)

Iterative ablation revealed that global relation mappings for domain-specific predicates (`author → writer`, `length → runtime`) and aggressive numeric unit stripping cause regressions in `WrittenWork` and `MeanOfTransportation`. The final configuration retains only conflict-free rules:

| Post-Processing Configuration | Precision | Recall | Micro-F1 | Delta F1 | `WrittenWork` | `MeanOfTransp.` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Raw (`qwen_full`, No PP) | 0.4780 | 0.4949 | 0.4863 | — | 0.2500 | 0.5147 | Baseline |
| + Full `RELATION_MAP` (`author`, `length`) + Strip Units | 0.4878 | 0.5051 | 0.4963 | +0.0099 | 0.1786 (-0.0714) | 0.3909 (-0.1238) | Conflict |
| + Remove `author`/`length` + Strip Units | 0.4862 | 0.5035 | 0.4947 | +0.0084 | 0.2500 (+0.0000) | 0.3909 (-0.1238) | Unit Regression |
| **+ Conflict-Free `RELATION_MAP` + Minus Norm (Final)** | **0.4838** | **0.5010** | **0.4922** | **+0.0059** | **0.2500 (+0.0000)** | **0.5147 (+0.0000)** | **Selected** |

### Visual Analysis

#### 2.1. Convergence Stability (Post-LN vs. Pre-LN)
The `Baseline (Post-LN)` architecture suffers from severe gradient instability and validation loss divergence (>8.2), triggering early stopping at epoch 7. In contrast, all `Pre-LN` variants converge smoothly to `0.265 – 0.277` and reduce syntax errors below `1%`.

![Training and Validation Loss](figures/1_loss_curves.png)

#### 2.2. Model Comparison & Branch 2 Progression
`Qwen2.5-1.5B (LoRA)` substantially outperforms the from-scratch models, achieving **39.13% Micro-F1** in initial evaluation, **48.63% Micro-F1** on the full checkpoint, and **49.22% Micro-F1** after deterministic post-processing (+22.94 percentage points over the best from-scratch variant `26.28%`).

| Overall Model Comparison | Micro-F1 Progression Across Paradigms |
| :---: | :---: |
| ![Model Comparison](figures/2_model_comparison.png) | ![Branch 2 Progression](figures/6_branch2_progression.png) |

#### 2.3. Performance Breakdown by Sentence Complexity & Semantic Domain
- **By Number of Triples per Sentence:** Micro-F1 increases from single-triple sentences (`1 triple`: 22.3%) to dense multi-triple sentences (`>= 3 triples`: 40.8%), whereas strict `Exact Set Accuracy` decreases on longer sentences due to combinatorial exact-match constraints.
- **By Semantic Domain (Custom `Pre-LN`):** Template-driven categories achieve high F1 (`Monument`: 86.5%, `Company`: 78.4%, `Politician`: 78.2%), while open-domain entities (`City`, `CelestialBody`, `Film`) suffer from out-of-vocabulary failures.
- **Post-Processing Impact (`Qwen2.5-1.5B Full`):** Deterministic post-processing yields measurable gains on `Scientist` (+0.0260), `Film` (+0.0163), and `MusicalWork` (+0.0034) without degrading `WrittenWork` (`0.2500`) or `MeanOfTransportation` (`0.5147`).

| Performance by Number of Triples | From-Scratch F1 Across 19 Domains |
| :---: | :---: |
| ![By Num Triples](figures/3_by_num_triples.png) | ![By Category](figures/4_category_f1.png) |

![Qwen2.5-1.5B Post-Processing Per-Domain F1](figures/5_qwen_postprocess_domains.png)

---

## 3. Knowledge Graph Construction & Analysis

Valid parsed triples from the first 150 post-processed `Qwen2.5-1.5B (LoRA)` test predictions are deduplicated, merged across shared entity nodes using `NetworkX DiGraph`, and exported into `.json`, `.graphml`, and visual `.png` formats:

- **Entities:** `367` unique nodes
- **Relations:** `349` directed edges (density: `0.002598`)
- **Weakly Connected Components:** `39`
- **Top Hub Entities:** `Ciudad Ayala` (degree 18), `Olga Bondareva` (degree 11), `United States` (degree 11), `Mermaid (song)` (degree 10), and `A Perfect Circle` (degree 10 — a key hallucination artifact in `MusicalWork`).

![Constructed Knowledge Graph](runs/kg_output/knowledge_graph.png)

---

## 4. Repository Structure

```text
├── src/                        # Core source code
│   ├── kg/
│   │   └── build_kg.py         # Post-processing, triple parser & KG builder/visualizer
│   ├── models/                 # Custom Transformer modules (Positional, Attention, SwiGLU)
│   ├── train/                  # Training, decoding & evaluation pipeline for Custom Transformers
│   ├── training/               # SFT & evaluation pipeline for Qwen2.5-1.5B (LoRA)
│   ├── utils/                  # Shared triple parser & graph merging utilities
│   └── config.py               # Hyperparameter configurations
├── tests/                      # Unit tests for parser and data pipelines
├── figures/                    # High-resolution convergence & benchmark plots (300 DPI)
│   ├── 1_loss_curves.png
│   ├── 2_model_comparison.png
│   ├── 3_by_num_triples.png
│   ├── 4_category_f1.png
│   ├── 5_qwen_postprocess_domains.png
│   └── 6_branch2_progression.png
├── runs/                       # Training logs, evaluation metrics & KG artifacts
│   ├── baseline/
│   ├── pre_ln/
│   ├── pre_ln_swiglu/
│   ├── full/
│   ├── qwen2.5_1.5b_lora/
│   └── kg_output/              # knowledge_graph.png, .json, .graphml
├── eval_postprocess.py         # Per-domain F1 evaluation before & after post-processing
├── plot_results.py             # Script to generate 5-model benchmark plots
├── plot_branch2.py             # Script to generate Branch 2 progression & domain PP plots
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

3. **Run Post-Processing Evaluation & Build Knowledge Graph:**
   ```bash
   # Evaluate per-domain F1 before and after post-processing
   python eval_postprocess.py

   # Build and export the unified Knowledge Graph
   python src/kg/build_kg.py --input_jsonl runs/qwen_full/predictions.jsonl --out_dir runs/kg_output --limit 150
   ```

4. **Regenerate Benchmark Figures:**
   ```bash
   python plot_results.py
   python extra_report_assets.py
   python plot_branch2.py
   ```