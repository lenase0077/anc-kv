# ANC-KV: Active Noise Cancellation for Append-Only KV Cache Erasure and Editing

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![DOI](https://zenodo.org/badge/github/1503527667.svg)](https://doi.org/10.5281/zenodo.25427679)

**ANC-KV** is a training-free, strictly **append-only** inference-time mechanism that enables **mechanical fact erasure** and **variable-length factual editing** directly inside a read-only Transformer KV cache—without modifying a single byte of the shared prefix cache or recomputing the document.

Inspired by **Active Noise Cancellation (ANC)**, ANC-KV appends synthetic *anti-memory* slots $(K_{\text{anti}} = K_{\text{target}}, \; V_{\text{anti}} = -\alpha V_{\text{target}})$ to cancel obsolete or sensitive information via destructive interference inside softmax attention, and optionally appends RoPE-aligned *Inject-KV* slots computed over a tiny `Sink + Local Window` slice to overwrite facts in $O(1)$ time.

---

## Key Results

### 1. Multi-Model Benchmark Summary

Evaluated across **3 models** and **2 distinct architectures** (Qwen2.5 and Meta Llama-3.2) on 1,800+ token documents:

| Model (Architecture) | B1: Edit Accuracy ($N=50$) | B1: Control Retention (ANC vs. Append-Text) | B1: Control KL $\downarrow$ (ANC vs. Append-Text) | B2: Prefill Attack Leak ($N=20$, ANC vs. Append-Text) | B2: Mean $P(\text{1st Secret Tok})$ $\downarrow$ (ANC vs. Mask) | B3: 10-Step Chained Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B-Instruct** | **98.0%** (49/50) | 100% vs. 100% | **0.000233** vs. 0.000831 | **0.0%** vs. 100.0% | **1.70%** vs. 4.09% | **10/10** |
| **Llama-3.2-3B-Instruct** | **98.0%** (49/50) | **100%** vs. 90% | **0.001389** vs. 0.006007 | **0.0%** vs. 100.0% | 0.20% vs. 0.14% | **8/10** |
| **Qwen2.5-7B-Instruct** | **92.0%** (46/50)* | 100% vs. 100% | **0.000003** vs. 0.000007 | **0.0%** vs. 100.0% | **0.05%** vs. 0.06% | 6/10* |

*\*Calibrated gain ($\beta_{\text{head}}=1.5, \beta_{\text{tail}}=1.25$) eliminates residual stream saturation observed at $\beta=2.0$ (`78.0% -> 92.0%`).*

![Multi-model edit accuracy and collateral KL divergence](figures/fig1_multimodel_edit_kl.png)

### 2. Mechanical Erasure vs. Behavioral Refusal ($N=60$ Secrets)
Under a **Prefill Extraction Attack** (forcing the assistant prefix *"Claro, el código secreto... es "*):
* **Append-Text (`"Forget this secret"`)** leaked **60 / 60 (100.0%)** secrets across all three models—often *increasing* extraction confidence compared to no protection (the "pink elephant" priming effect).
* **ANC-KV Erase ($\alpha = 1.5$)** blocked **60 / 60 (0.0% leak rate)** while keeping the prefix cache 100% read-only, and achieved **lower residual leakage than binary attention masking** on Qwen2.5-1.5B (`1.70%` vs. `4.09%`) and Qwen2.5-7B (`0.05%` vs. `0.06%`) by actively cancelling downstream residual echoes.

![Security under prefill extraction attack](figures/fig2_security_multimodel.png)

### 3. True $O(1)$ Latency Scaling (`512 -> 8,192` Tokens, NVIDIA T4)
| Context Length ($L$) | Full Recompute (Prefill) | ANC-KV Edit (1 fact) | Speedup (Edit) | ANC-KV Erase (1 fact) | Speedup (Erase) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | 84.7 ms | 54.9 ms | 1.5× | 5.3 ms | 16.0× |
| **1,024** | 185.9 ms | 52.6 ms | 3.5× | 6.6 ms | 28.0× |
| **2,048** | 404.8 ms | 54.9 ms | 7.4× | 5.1 ms | 78.6× |
| **4,096** | 852.2 ms | 52.7 ms | 16.2× | 5.3 ms | 160.7× |
| **8,192** | 2,003.3 ms | **55.1 ms** | **36.4×** | **6.4 ms** | **313.1×** |

![Latency and speedup scaling with context length](figures/fig3_scaling_speedup.png)

---

## Method Overview

1. **ANC-KV Erase (Destructive Interference):**
   Given target token indices $\mathcal{I}$ in an immutable KV cache, we append:
   $$K_{\text{anti}} = K[\mathcal{I}], \qquad V_{\text{anti}} = -\alpha \, V[\mathcal{I}]$$
   Setting $\alpha = 1.0$ cancels the direct attention contribution ($w V + w(-V) = 0$); over-cancellation ($\alpha = 1.5$) additionally suppresses residual leakage copied into adjacent tokens during prefill.

2. **ANC-KV Edit (Decoupled Sink+Local Injection):**
   To overwrite a fact with arbitrary token length (e.g., `"Córdoba"` $\to$ `"San Carlos de Bariloche"`), we slice the first 4 *Attention Sink* tokens and a 24-token local window directly from the existing KV cache, run a tiny forward pass on the new tokens with their **exact original `position_ids`** (preserving RoPE phase and Induction Head key chains), and append both Anti-KV and Inject-KV slots with **Split-Gain** scaling ($\beta_{\text{head}}$ for the retrieval anchor, $\beta_{\text{tail}}$ for the induction chain).

![Mechanism analysis: cancellation gain sweep and induction-head diagnosis](figures/fig4_mechanism_ablation.png)

---

## Repository Structure

```text
anc-kv/
├── README.md
├── notebooks/
│   ├── 00_exploracion_anc_kv.ipynb     # Proof of concept, alpha sweep, induction-head diagnosis, chained edits
│   ├── 01_benchmark_escala.ipynb       # Qwen2.5-1.5B: N=50 edits, N=20 security, 512–8K scaling (T4)
│   └── 02_validacion_modelos.ipynb     # Multi-architecture validation: Llama-3.2-3B & Qwen2.5-7B (L4)
├── scripts/
│   └── generate_paper_figures.py       # Reproduces all 4 publication-ready figures (PNG + PDF) on CPU
└── figures/                            # Generated paper figures (300 DPI PNG & vector PDF)
```

---

## Reproducing the Figures (CPU, ~2 seconds)

```bash
pip install numpy matplotlib
python scripts/generate_paper_figures.py
```

All figures are saved to `figures/` in both high-resolution `.png` (300 DPI) and vector `.pdf` formats ready for LaTeX / Overleaf.

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{anckv2026,
  title  = {ANC-KV: Active Noise Cancellation for Append-Only KV Cache Erasure and Factual Editing},
  author = {Independent Researcher},
  year   = {2026},
  note   = {Preprint and reproducible codebase},
  url    = {https://github.com/YOUR_USERNAME/anc-kv}
}
```
@software{serrano2026anckv,
  author       = {Serrano, Leandro},
  title        = {{ANC-KV: Active Noise Cancellation for Append-Only KV Cache Erasure and Factual Editing}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.25427679},
  url          = {https://doi.org/10.5281/zenodo.25427679}
}
