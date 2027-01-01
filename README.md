# FOWG — Forward-Only Weight Generation

**Zero-Grad Iterative Graph HyperNetwork for Unseen Tabular PyTorch Architectures**

[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.12%2Bcu126-ee4c2c.svg)](https://pytorch.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![Hardware](https://img.shields.io/badge/GPU-RTX%202050%20(4GB)-76b900.svg)](https://github.com/Priyanshu-i/fowg)
[![Repo](https://img.shields.io/badge/GitHub-Priyanshu--i%2Ffowg-181717.svg)](https://github.com/Priyanshu-i/fowg)

**FOWG** trains a compact **18.34M-parameter** (`~35 MB` BF16) meta-model (*Creator*) purely on synthetic Structural Causal Model (SCM) tasks and procedural `torch.fx` computation graphs. At deployment, given **any unseen PyTorch `nn.Module`** and a small tabular support set `(X_support, Y_support)`, the Creator:

1. Encodes the traced `torch.fx` DAG and an 8-bin quantile conditional task profile `E[Y | X_j]` with a **4-layer bidirectional Graphormer**.
2. Emits variance-preserving initial weights `W_0` via a **shape-agnostic low-rank + 16×16 chunked decoder**.
3. Runs **`K = 4` pure `torch.no_grad()` forward passes** via `torch.func.functional_call`, reading output residuals and detached per-layer activation summaries, propagating error signals along **reverse DAG edges**, and applying **meta-learned Direct Feedback Alignment + normalized LMS output-head updates** (`W_{t+1} = W_t + ΔW_t`).

**At inference: zero `.backward()` calls, zero `W^T` weight transposes, and zero optimizer states.**

---

## Key Highlights (Measured on NVIDIA GeForce RTX 2050, 4 GB VRAM)

- **100% Architecture Coverage:** `1,500 / 1,500` procedural architectures (`1,300` train / `200` strictly unseen held-out test) across 6 families (`mlp`, `resnet`, `swiglu`, `feature_tokenizer`, `bottleneck`, `hybrid`) trace cleanly with `torch.fx` and execute via `torch.func.functional_call`.
- **Ultra-Low Compute & VRAM Footprint:**
  - Creator size: **`18,341,947` params** (`~35 MB` in BF16/FP16).
  - Peak meta-training VRAM (`meta_batch_size=4, K=4`): **`0.529 GB`** on a 4 GB RTX 2050.
  - Zero-grad inference latency (`K=4`, native BF16 + CUDA Graph): **`11.99 ms`** (Gate 2) / **`14.39 ms`** (Eval 1 steady-state).
- **Monotonic Forward-Only Convergence:** Strictly decreasing `L_0 > L_1 > L_2 > L_3 > L_4` on **5/5 seeds** (`+30.6% ± 4.1%` drop on unseen SCM tasks & unseen architectures) and **10/10 validation checkpoints** during `gate3b_scm_1k`.
- **Near-Zero Architecture Generalization Gap:** `0.5778` (seen train archs) vs. `0.5798` (unseen test archs) — a **`0.0020`** loss gap.
- **Emergent Dummy-Column Immunity:** With **zero** explicit sparsity penalty, `W_0` suppresses pure random noise columns to **`0.040×`** the L2 norm of causal columns (~`25×` reduction), settling at `0.297×` after `K = 4` forward-only updates.
- **Zero-Shot Real-World Transfer (OpenML-CC18, 18 datasets):** Trained *only* on synthetic SCMs, reaches **`0.858` mean ROC-AUC** (`16.5×` faster than 200-epoch Adam on the exact same child architecture, up to **`30.7×`** speedup) and beats both Adam and `HistGradientBoosting` on `wdbc` (`1.000`), `heart-statlog` (`0.908`), `blood-transfusion` (`0.786`), `ilpd` (`0.712`), and `seeds` (`0.999`).
- **Tiny Deployable Specialists:** Per-channel **INT8+gzip** achieves **`4.00×`** compression (**`25.27 KB`**, lossless `ΔAUC = +0.0000`, `ΔLoss = -0.00014`); bit-packed **INT4+gzip** achieves **`9.01×`** compression (**`11.07 KB`**, `3.64 bpp`, `ΔAUC = -0.0049`).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Unseen nn.Module<br/>(torch.fx DAG)"] --> B["4-Layer Bidirectional<br/>Graphormer Encoder"]
    D["Support Set<br/>(X_sup, Y_sup)"] --> C["Task Context Encoder<br/>(16 stats + 8-bin E[Y|X_j])"]
    C --> B
    B --> E["Shape-Agnostic<br/>Weight Decoder (W_0)"]
    E --> F["Child Forward Pass<br/>functional_call (no_grad)"]
    F --> G["Detached Act Stats<br/>& Output Residual E_t"]
    G --> H["Reverse-Edge MP +<br/>Meta-Learned DFA / LMS"]
    H -->|"W_{t+1} = W_t + ΔW_t (K=4)"| F
    H --> I["W_final → INT8 / INT4 + gzip<br/>(4–25 KB specialist)"]
```

| Module | File | Role |
|---|---|---|
| SCM Task Generator | [`src/data/scm_generator.py`](src/data/scm_generator.py) | On-the-fly CPU generator (`1.66 ms/task`), tiered nonlinear DAGs, known Bayes ceiling, shuffled dummy columns |
| Primitives & Zoo | [`src/arch/primitives.py`](src/arch/primitives.py), [`src/arch/zoo_generator.py`](src/arch/zoo_generator.py) | `Linear`, `RMSNorm`, `LayerNorm`, `GELU`, `SiLU`, `ResidualAdd`, `SwiGLU`; 1,500 deduplicated specs (`5K–100K` params) |
| FX DAG Parser | [`src/arch/fx_graph.py`](src/arch/fx_graph.py) | Traces any module to `node_features [N, 6]`, `edge_index_fwd`, `edge_index_rev`, `param_to_node`, unique `dag_id` |
| Graph & Task Encoder | [`src/model/graph_encoder.py`](src/model/graph_encoder.py) | 4-layer Graphormer (`d_model=256, n_heads=8`) + Set-Attention encoder with 8-bin conditional profile |
| Weight Decoder | [`src/model/weight_decoder.py`](src/model/weight_decoder.py) | Batched low-rank (`U @ V^T`) + `16×16` chunked residual decoder with fan-in variance-preserving scaling & feature gating |
| Forward-Only Updater | [`src/model/forward_updater.py`](src/model/forward_updater.py) | Reverse-edge message passing + meta-learned DFA feedback matrices `B_l` + normalized LMS output-head step |
| Creator Wrapper | [`src/model/creator.py`](src/model/creator.py) | End-to-end `CreatorModel` + `infer_weights()` with automatic `torch.cuda.CUDAGraph` capture |
| Outer-Loop Trainer | [`src/train_meta.py`](src/train_meta.py) | Resumable meta-trainer (`--mode symbolic\|scm`, `--no_reverse_edges`, JSONL/CSV logs) |
| Evaluation & Export | [`src/eval/benchmarks.py`](src/eval/benchmarks.py), [`src/eval/export_pack.py`](src/eval/export_pack.py) | 5-seed SCM, zero-shot OpenML-CC18, ablations, INT8/INT4 bit-packing, 300-DPI PDF/PNG figures |

---

## Benchmark Results

### Gate Verification Summary

| Gate | Check | Result |
|---|---|---|
| **Gate 1** | SCM generator CPU latency | `1.661 ms/task` mean (`< 2.0 ms` target), dummy `\|corr(x, y)\| = 0.0494` |
| **Gate 1** | `torch.fx` tracing & `functional_call` | `1,500 / 1,500` passed (`1,300` train / `200` test, `5,009–99,865` params) |
| **Gate 2** | Creator size & `W_0` depth-8 stability | `18,076,205` base params (`18,341,947` w/ DFA head); `deep_mlp_8` std `[0.356, 1.196]` |
| **Gate 2** | Zero-grad CUDA Graph inference (`K=4`, BF16) | `11.99 ms` (`max \|W_cg - W_eager\| = 0.00000`, zero child `.grad`) |
| **Gate 2** | Peak meta-training VRAM (worst-case ~100K SwiGLU) | `0.419 GB` (`meta_bs=2, K=4, BF16`; budget `< 3.0 GB`) |
| **Gate 3A** | Symbolic 1D/2D warm-up (300 steps, unseen archs) | `0.4451 → 0.2160 → 0.1728 → 0.1397 → 0.1215` (**`+72.7%` drop**, `mono=True`) |
| **Gate 3B** | Tabular SCM meta-training (`gate3b_scm_1k`, 1,000 steps) | `0.8650 → 0.6927 → 0.6598 → 0.6162 → 0.5993` (**`+30.7%` drop**, **10/10** val checkpoints monotonic, `0.529 GB` VRAM, `0` NaNs) |

### Eval 1: 5-Seed Synthetic SCM Suite (Unseen Architectures × Unseen Tasks)

Evaluated from `gate3b_scm_1k/best.pt` across `5 seeds × 30 tasks = 150` unseen pairs:

- **`L_0 → L_4` (mean ± std across 5 seeds):** `[0.8533 ± 0.0281, 0.6815 ± 0.0179, 0.6315 ± 0.0144, 0.6028 ± 0.0140, 0.5913 ± 0.0171]`
- **Mean drop:** **`+30.6% ± 4.1%`** | **Strict task-level monotonicity:** `53.3% ± 7.6%` (`5/5` seeds mean-monotonic)
- **Steady-state CUDA Graph latency (`K=4`, BF16, unseen `resnet`):** **`14.39 ms`**

| Unseen Family (`n`) | `L_0` | `L_1` | `L_2` | `L_3` | `L_4` | Drop (`mean ± std`) |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid` (18) | 0.8453 | 0.6374 | 0.5716 | 0.5412 | 0.5246 | **+38.0% ± 17.0%** |
| `swiglu` (23) | 0.6914 | 0.5181 | 0.4870 | 0.4580 | 0.4507 | **+35.2% ± 16.0%** |
| `bottleneck` (29) | 0.8702 | 0.6952 | 0.6535 | 0.6146 | 0.6030 | **+33.5% ± 17.7%** |
| `resnet` (24) | 0.8082 | 0.6382 | 0.6047 | 0.5771 | 0.5687 | **+31.1% ± 18.7%** |
| `feature_tokenizer` (32) | 0.9352 | 0.7456 | 0.6765 | 0.6592 | 0.6474 | **+29.2% ± 15.4%** |
| `mlp` (24) | 0.9302 | 0.8127 | 0.7549 | 0.7243 | 0.7098 | **+26.0% ± 15.7%** |

**Bayes-Optimal Ceiling Comparison (`n = 50` per task type):**

| Task Type | Creator (`K=4`, zero-grad) | Bayes / Oracle Ceiling | Gap |
|---|---:|---:|---:|
| Regression RMSE | `0.781 ± 0.174` | `0.187 ± 0.074` | `+0.594` |
| Binary Accuracy | `0.767 ± 0.076` | `0.926 ± 0.047` | `-0.159` |
| Multiclass Accuracy | `0.582 ± 0.116` | `0.874 ± 0.058` | `-0.292` |

**Emergent Dummy-Column Immunity (`||W_dummy||_2 / ||W_causal||_2`, first Linear layer):**

| Step `t` | `t = 0 (W_0)` | `t = 1` | `t = 2` | `t = 3` | `t = 4 (W_4)` |
|---|---:|---:|---:|---:|---:|
| Mean ± Std | **`0.040 ± 0.152`** | `0.137 ± 0.165` | `0.226 ± 0.190` | `0.274 ± 0.207` | `0.297 ± 0.211` |

| Monotonic Convergence | Dummy-Column Immunity |
|:---:|:---:|
| ![Monotonic Convergence](artifacts/eval/figures/fig1_monotonic_convergence.png) | ![Dummy Column Immunity](artifacts/eval/figures/fig2_dummy_immunity.png) |

---

### Eval 2: Zero-Shot Real-World OpenML-CC18 Benchmark (18 Datasets)

Creator trained **only** on synthetic SCMs, evaluated zero-shot on unseen architecture `resnet_0424` (80/20 split, leakage-free standardization):

| Aggregate Metric | Creator (`K=4`, zero-grad) | 200-epoch Adam (same arch) | HistGradientBoosting |
|---|---:|---:|---:|
| **Classification ROC-AUC** (`n = 14`) | **0.858 ± 0.127** | 0.889 ± 0.124 | 0.878 ± 0.130 |
| **Classification Accuracy** (`n = 15`) | **0.798 ± 0.111** | 0.851 ± 0.120 | 0.822 ± 0.115 |
| **Regression RMSE** (`n = 3`) | 0.629 ± 0.264 | 0.180 ± 0.079 | 0.207 ± 0.049 |
| **Wall-Clock Time (ms)** (`n = 18`) | **65.1 ± 8.4 ms** | 1,139.3 ± 713.2 ms | 800.2 ± 1,273.4 ms |
| **Mean Speedup vs. 200-epoch Adam** | **16.5× ± 8.2×** *(up to 30.7×)* | `1.0×` | — |
| **Compressed Child Size** | **`7.84 KB` (INT8) / `4.31 KB` (INT4+gz)** | — | — |

**Notable Zero-Shot Wins (outperforms both Adam-200 and HistGB):** `wdbc` (AUC **`1.000`**, `97.4%` acc, `28.4×` faster), `heart-statlog` (**`0.908`**, `9.9×` faster), `blood-transfusion` (**`0.786`**, `26.3×` faster), `ilpd` (**`0.712`**, `28.6×` faster), and `seeds` (**`0.999`**, `10.5×` faster). See full per-dataset breakdown in [`artifacts/eval/eval2_openml.csv`](artifacts/eval/eval2_openml.csv).

---

### Eval 3: Ablation Study (5 Seeds × 24 Tasks = 120 Pairs)

| Ablation Condition | Mean Query Loss ± Std | Comparison |
|---|---:|---|
| `one_shot_w0_unseen` (no updates) | `0.8381 ± 0.4274` | Baseline `W_0` |
| **`iterative_k4_unseen_rev` (Ours)** | **`0.5798 ± 0.3479`** | **-30.8% vs. `W_0`** |
| `iterative_k4_seen_rev` (train-split archs) | `0.5778 ± 0.3471` | Only `0.0020` gap vs. unseen |
| `iterative_k4_unseen_norev_inf` (rev off at inference) | `0.7262 ± 0.4215` | +25.3% worse |
| `iterative_k4_unseen_norev_trained` (`ablation_no_rev_300`) | `0.7029 ± 0.4063` | +21.2% worse |

Matched-step reverse-edge control at **step 300**: `gate3b_scm_1k` (`val_L4 = 0.6208`, `+34.1%` drop) vs. `ablation_no_rev_300` (`val_L4 = 0.7166`, `+14.5%` drop).

---

### Eval 4: Quantization Retention (`export_pack.py`, 10 Unseen Child Models)

| Format | Compressed Size (KB) | Ratio vs. FP32 | Effective bpp | Δ Query Loss | Δ ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `FP32 + gzip` | `97.46 ± 55.68` | `1.07×` | `29.96` | `+0.00000` | `+0.0000` |
| `FP16 + gzip` | `48.65 ± 27.70` | `2.14×` | `14.97` | `-0.00000` | `+0.0001` |
| **`INT8 + gzip`** | **`25.27 ± 13.11`** | **`4.00×`** | **`8.03`** | **`-0.00014`** | **`+0.0000`** *(lossless)* |
| **`INT4 + gzip`** | **`11.07 ± 5.29`** | **`9.01×`** | **`3.64`** | **`+0.00323`** | **`-0.0049`** |

| OpenML-CC18 Pareto | Quantization Footprint |
|:---:|:---:|
| ![OpenML Pareto](artifacts/eval/figures/fig3_openml_pareto.png) | ![Quantization Footprint](artifacts/eval/figures/fig4_quantization_footprint.png) |

---

### Eval 5: Scalability Analysis (Zero Retraining, `n = 150` Unseen Pairs)

Computed from `eval1_scm_summary.csv`, `arch_zoo_split.json`, and `gate3b_scm_1k` validation logs via [`src/eval/scalability_analysis.py`](src/eval/scalability_analysis.py):

- **Child parameter scaling (`5K–100K`):** Relative drop increases across buckets — `5K–15K` (`n=54`: `+27.86 ± 16.52%`, `L_4=0.6573`), `15K–35K` (`n=48`: `+33.02 ± 17.03%`, `L_4=0.5604`), `35K–65K` (`n=22`: `+35.53 ± 19.10%`, `L_4=0.5182`), `65K–100K` (`n=26`: `+34.60 ± 15.35%`, `L_4=0.5732`); **Spearman `ρ = +0.1846` (`p = 0.0238`)** vs. drop% (`ρ = -0.1023`, `p = 0.2127` vs. `L_4`).
- **DAG node scaling (`8–55` nodes, `7–64` edges):** Flat refinement with zero degradation — `8–17` (`n=40`: `+31.13 ± 16.30%`), `18–24` (`n=39`: `+32.44 ± 19.98%`), `26–36` (`n=36`: `+32.62 ± 15.71%`), `37–55` (`n=35`: `+31.03 ± 16.09%`); **Spearman `ρ = +0.0199` (`p = 0.8086`)** vs. drop% (`ρ = +0.0497`, `p = 0.5459` vs. `L_4`; blocks `ρ = -0.0578`, `p = 0.4820`).
- **Meta-training compute scaling (`step 100 → 1,000`):** Overall `val_L_4` drops `0.6942 → 0.5993` (`-13.7%`), fit by power-law **`L(s) = 0.9165 · s^(-0.0632)` (`R² = 0.9260`)** and log-linear `L(s) = 0.8713 - 0.0405 ln(s)` (`R² = 0.9176`). Per-task: regression `0.3241 → 0.2606` (`-19.6%`, `α = 0.0890`), multiclass `1.1722 → 0.9907` (`-15.5%`, `α = 0.0759`), binary `0.5863 → 0.5465` (`-6.8%`, `α = 0.0257`). Illustrative power-law extrapolation at step `5,000`: `0.5351`.

![Scalability Analysis](artifacts/eval/figures/fig5_scalability.png)

---

## Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/Priyanshu-i/fowg.git
cd fowg
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install torch numpy scipy scikit-learn pandas matplotlib
# Optional tree baselines (Eval 2 automatically falls back to HistGradientBoosting if omitted):
# pip install xgboost lightgbm
```

Tested with **Python 3.11.8**, **PyTorch 2.12.0+cu126**, **NumPy 2.2.6**, on an **NVIDIA GeForce RTX 2050 (4 GB VRAM)**.

### 2. Build Architecture Zoo & Run Gate 1 / Gate 2 Tests

```bash
python src/build_zoo.py
python tests/test_phase1.py
python tests/test_phase2.py
```

### 3. Outer-Loop Meta-Training (Phase 3)

```bash
# Gate 3A: Fast 1D/2D symbolic math warm-up (300 steps)
python -u src/train_meta.py --mode symbolic --run_name gate3a_symbolic \
    --steps 300 --meta_batch_size 4 --eval_every 50 --log_every 20 --save_every 150 --num_val_tasks 24 --no_bf16

# Gate 3B: Full tabular SCM meta-training (1,000 steps)
python -u src/train_meta.py --mode scm --run_name gate3b_scm_1k \
    --steps 1000 --meta_batch_size 4 --k_steps 4 --eval_every 100 --log_every 50 --save_every 250 --num_val_tasks 30 --no_bf16

# Reverse-edge ablation control (300 steps)
python -u src/train_meta.py --mode scm --run_name ablation_no_rev_300 \
    --no_reverse_edges --steps 300 --meta_batch_size 4 --k_steps 4 --eval_every 100 --log_every 50 --save_every 150 --num_val_tasks 30 --no_bf16
```

*(Add `--resume` to continue any interrupted run from `artifacts/checkpoints/<run_name>/latest.pt`. Remove `--no_bf16` to enable `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.)*

### 4. Full Phase 4 Benchmarks & Figures

```bash
python -u src/eval/benchmarks.py \
    --ckpt artifacts/checkpoints/gate3b_scm_1k/best.pt \
    --norev_ckpt artifacts/checkpoints/ablation_no_rev_300/best.pt \
    --evals scm,openml,ablations,quant \
    --seeds 5 --max_openml 20 --k_steps 4 --out_dir artifacts/eval
# Zero-retraining scalability analysis & fig5_scalability.pdf/.png
python -u src/eval/scalability_analysis.py
```

All raw metrics save under `artifacts/eval/*.json` and `*.csv`, Figures 1–4 (300-DPI PDF/PNG) save under `artifacts/eval/figures/`, and Figure 5 (`fig5_scalability.pdf/.png`) saves directly under `artifacts/eval/`.

---

## Repository Structure

```text
fowg/
├── src/
│   ├── config.py                # Dataclass configs (SCM, Zoo, MetaTrain)
│   ├── build_zoo.py             # Generates artifacts/arch_zoo_split.json
│   ├── train_meta.py            # Outer-loop meta-training (symbolic & SCM)
│   ├── data/scm_generator.py    # Fast procedural SCM & symbolic task generator
│   ├── arch/
│   │   ├── primitives.py        # Linear, RMSNorm, LayerNorm, GELU, SiLU, ResidualAdd, SwiGLU
│   │   ├── zoo_generator.py     # 1,500+ procedural tabular architecture specs
│   │   └── fx_graph.py          # torch.fx Computation DAG parser
│   ├── model/
│   │   ├── graph_encoder.py     # 4-layer bidirectional Graphormer + Task Context Encoder
│   │   ├── weight_decoder.py    # Shape-agnostic low-rank + 16x16 chunked decoder
│   │   ├── forward_updater.py   # Reverse-edge MP + meta-learned DFA / LMS updater
│   │   └── creator.py           # Top-level CreatorModel + CUDA Graph infer_weights()
│   └── eval/
│       ├── benchmarks.py            # Eval 1–4 + 300-DPI PDF/PNG figure generation
│       ├── export_pack.py           # Per-channel INT8 / bit-packed INT4 + gzip export
│       └── scalability_analysis.py  # Eval 5 zero-retraining scaling analysis + fig5
├── paper/
│   ├── main.tex                     # Two-column arXiv LaTeX manuscript
│   ├── references.bib               # Verified BibTeX bibliography (15 entries)
│   └── README_COMPILE.md            # Local & Overleaf build checklist
├── tests/
│   ├── test_phase1.py               # Gate 1: SCM speed & 1,500/1,500 FX/functional_call
│   └── test_phase2.py               # Gate 2: stability, zero-grad speed, peak VRAM < 3 GB
└── artifacts/
    ├── arch_zoo_split.json          # Deterministic 1,300 train / 200 test split
    ├── logs/                        # Training logs (JSONL, CSV, summaries)
    └── eval/                        # Benchmark JSON/CSV tables & PDF/PNG figures (1–5)
```

---

## Limitations & Future Work

- **Zero-shot regression gap:** On the 3 OpenML regression datasets (`yacht-hydrodynamics`, `autoMpg`, `cpu_small`), RMSE (`0.629`) lags behind 200-epoch Adam (`0.180`) and `HistGradientBoosting` (`0.207`), unlike classification where ROC-AUC (`0.858`) is close to Adam (`0.889`) and HistGB (`0.878`). Longer meta-training (`5K–10K` steps) and regression-balanced task sampling are natural next steps.
- **Dummy-column residual floor:** `W_0` strongly suppresses dummy columns (`0.040×`), while additive DFA updates introduce a small residual floor (`0.297×` at `t=4`). Gating DFA updates with the initial `feat_col_gate` mask is a promising fix.
- **Eager vs. CUDA Graph latency:** Standalone CUDA Graph replay runs in `11.99–14.39 ms` (`7.26 ms` pure GPU kernel time), whereas OpenML per-dataset timings (`~65 ms`) include BF16 sync/clone overhead and Windows eager Python launch latency is substantially higher without graphs.
- **Untested scaling boundaries:** Two regimes remain untested beyond our 4 GB VRAM setup: (i) the `O(F²)` Set-Attention cost inside `TaskContextEncoder` for high-dimensional inputs (`F ≫ 50`), and (ii) 4-step meta-learned DFA credit assignment on very deep (`50+`-layer) or multi-million-parameter child networks.
- **Baseline scope:** `XGBoost` and `LightGBM` were not installed in the test environment; `benchmarks.py` supports them automatically when installed and currently compares against `sklearn`'s `HistGradientBoosting`.

---

## Citation

```bibtex
@misc{fowg2026,
  title  = {FOWG: Forward-Only Iterative Graph HyperNetwork for Zero-Grad Weight Generation on Tabular Architectures},
  author = {Singh, Priyanshu},
  year   = {2026},
  url    = {https://github.com/Priyanshu-i/fowg}
}
```
