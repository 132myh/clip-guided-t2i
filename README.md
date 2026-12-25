# CLIP-Guided Text-to-Image Generation Toolkit

[![CI](https://github.com/132myh/clip-guided-t2i/actions/workflows/ci.yml/badge.svg)](https://github.com/132myh/clip-guided-t2i/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/132myh/clip-guided-t2i/blob/main/notebooks/Colab_Quickstart.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular PyTorch & Diffusers toolkit for **CLIP-guided text-to-image generation**, prompt optimization, local masked editing, sketch-conditioned synthesis, and **independent quantitative evaluation** — including a single-image CLI, a thread-safe 4-tab Gradio Web UI (ready for Hugging Face Spaces), and optional **SDXL-Turbo** + **PickScore** extensions.

---

## Visual Showcase

### 1. 4-Model Cross-Paradigm Comparison (`VQGAN+CLIP` vs. `CLIP-Guided DDIM` vs. `SD v1.5` vs. `SDXL-Turbo`)
![Cross-model comparison across photorealistic, artistic, and abstract prompts with CLIPScore and PickScore](assets/cross_model_comparison.jpg)

### 2. Interactive Prompt Comparison Lab (Before vs. After with `ViT-L/14` Delta)
![Prompt comparison UI showing Version A vs Version B outputs and quantitative metrics](assets/prompt_comparison_ui.jpg)

### 3. Local Masked Image Editing (Blended Latent Diffusion + Feathered Composite)
![Local masked editing examples including daytime sky to aurora borealis](assets/local_edit_showcase.jpg)

### 4. Multimodal Text + Sketch Generation (ControlNet-Scribble)
![Sketch-to-image synthesis across conditioning weights](assets/sketch_to_image_showcase.jpg)

---

## Core Benchmark Results

All metrics are evaluated independently using **OpenCLIP `ViT-L/14`** (strictly separate from the `ViT-B/32` and `ViT-B/16` guidance backbones to avoid Goodhart's Law overfitting), **PickScore (`ViT-H/14` human preference model)**, and the **LAION Aesthetic Predictor v2**. Full per-prompt JSON logs with portable relative paths live under [`results/`](results/).

### Cross-Model Comparison (`benchmarks/prompts_20.json`)

| Model | Samples | CLIPScore (`ViT-L/14`) ↑ | PickScore ↑ | Aesthetic (1–10) ↑ | Mean Latency (s) ↓ | Peak VRAM (GB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VQGAN+CLIP** (`spherical_cutouts_tv`) | `n = 20` | 66.89 ± 8.42 | 19.39 ± 1.32 | 4.82 ± 0.51 | 74.15 | 2.73 |
| **CLIP-Guided DDIM** (`pure_clip`) | `n = 6` subset | 36.18 ± 7.03 | 16.45 ± 1.87 | 3.99 ± 0.40 | 31.40 | 6.08 |
| **CLIP-Guided DDIM** (`hybrid`) | `n = 20` | 65.55 ± 6.52 | 20.69 ± 1.53 | 5.44 ± 0.38 | 33.50 | 6.08 |
| **Latent Diffusion** (SD v1.5 + PromptOpt) | `n = 20` | 69.07 ± 6.56 | 21.06 ± 1.25 | **5.82 ± 0.50** | 7.61 | **2.62** |
| **SDXL-Turbo** (ADD, 4 steps) | `n = 20` | **71.61 ± 6.75** | **22.92 ± 1.00** | 5.59 ± 0.28 | **1.33** | 7.48 |

**Key Quantitative Findings:**
- **Direct evidence of CLIP overfitting (Goodhart's Law):** `VQGAN+CLIP` slightly edges out `CLIP-Guided DDIM (hybrid)` on `ViT-L/14` CLIPScore (`66.89` vs. `65.55`, `+1.34`), yet trails sharply on human preference **PickScore** (`19.39` vs. `20.69`, `−1.30`) and **LAION Aesthetic** (`4.82` vs. `5.44`, `−0.62`).
- **Next-gen distilled leap (`SDXL-Turbo`):** In just **4 steps**, `SDXL-Turbo` ranks **#1 on PickScore across all 4 prompt categories** (`22.92 ± 1.00`, `+1.86` over SD v1.5 and `+3.53` over VQGAN+CLIP), **#1 on CLIPScore** (`71.61`, with a `+6.34` surge on `spatial_composition`), and runs **5.7× faster than SD v1.5** (`1.33 s` vs. `7.61 s`) and **55.8× faster than VQGAN+CLIP** (`74.15 s`).
- **VRAM & aesthetic nuance:** Prompt-engineered **SD v1.5** remains the lightest deployment option (`2.62 GB` vs. `7.48 GB` for SDXL-Turbo) and holds the highest LAION Aesthetic score (`5.82 ± 0.50`).

### Ablation & Bonus Module Summaries

- **Loss Ablation (`VQGAN+CLIP`, `n = 6`):** Cosine `59.46` (Aes `4.49`) → Spherical `56.75` (Aes `4.26`) → Spherical + Cutouts + TV **`71.58`** (Aes `4.96`) → Multi-CLIP Ensemble **`73.93`** (Aes `5.21`, `163.26 s`).
- **Local Masked Editing (`n = 4`):** Mean target CLIPScore gain **`+19.33`** (range `+5.29` to `+38.44`), mean unmasked background LPIPS **`0.003`** (range `0.0001` to `0.0070`), mean Aesthetic **`5.74`**.
- **Text + Sketch Conditioning (`n = 4`):** `ctrl=0.5` achieves CLIP `71.38` / Aes `6.22`; `ctrl=0.9` achieves `67.68` / `6.09`; `ctrl=1.3` achieves `65.51` / `6.01`.

![Category-wise alignment, CLIPScore vs PickScore comparison, and Human Preference-Speed-VRAM Pareto plot](assets/benchmark_pareto.png)

---

## System Architecture

![System architecture diagram](assets/system_architecture.png)

```text
clip-guided-t2i/
├── infer.py                      # Single-image CLI entry point (6 backends + optional eval)
├── app.py                        # Hugging Face Spaces / local Gradio launcher
├── configs/default_config.yaml   # Portable config with env var & HF mirror fallbacks
├── benchmarks/prompts_20.json    # 20 balanced prompts (4x5 categories) + edit/sketch cases
├── src/
│   ├── guidance/                 # Cosine/Spherical/TV losses, MakeCutouts, PromptOptimizer
│   ├── models/                   # VQGAN+CLIP, CLIP-DDIM, SD v1.5, SDXL-Turbo, Editor, Sketch
│   ├── metrics/                  # Independent ViT-L/14 + LAION Aesthetic + PickScore + LPIPS
│   ├── ui/app.py                 # Thread-safe 4-tab Gradio UI with presets & queue
│   └── utils/                    # Atomic checkpoints, portable paths, VRAM tracking
├── experiments/                  # smoke_test.py & resumable run_all_experiments.py
├── analysis/generate_figures.py  # Reproducible matplotlib figures & summary_stats.json
├── notebooks/Colab_Quickstart.ipynb
├── assets/                       # README showcase images & Gradio example inputs
├── results/                      # Portable relative-path metrics.json logs
├── tests/                        # CPU unit tests (pytest)
└── .github/workflows/ci.yml      # Ruff lint + Python 3.10/3.12 CPU test matrix
```

---

## Installation

```bash
git clone https://github.com/132myh/clip-guided-t2i.git
cd clip-guided-t2i

# Install PyTorch for your CUDA version first (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install package in editable mode (or add .[dev] for pytest & ruff)
pip install -e ".[dev]"
```

### Download Resilience & China Mirror Support
- All Hugging Face downloads respect `HF_ENDPOINT` (e.g., `export HF_ENDPOINT=https://hf-mirror.com`).
- LAION Aesthetic Predictor v2 weights resolve in order: **local override (`CLIP_T2I_AESTHETIC_WEIGHTS` or `aesthetic_weights_path`) → local cache (`~/.cache/clip_t2i`) → Hugging Face Hub (`ttj/sac-logos-ava1-l14-linearMSE`) → direct HTTP URL fallback → zero-shot fallback**.
- Override project/results paths anytime via `CLIP_T2I_ROOT` and `CLIP_T2I_RESULTS_DIR`.

---

## Quickstart: Single-Image CLI (`infer.py`)

```bash
# Latent Diffusion (SD v1.5 + prompt optimization)
python infer.py --model ldm \
  --prompt "a misty alpine lake surrounded by snow-capped peaks at sunrise" \
  --out outputs/lake.png --evaluate

# Fast 4-step SDXL-Turbo baseline (ADD distilled, cfg_scale=0.0)
python infer.py --model sdxl_turbo \
  --prompt "a golden retriever sitting in autumn maple leaves" \
  --out outputs/turbo.png --evaluate --pickscore

# Explicit CLIP-Guided DDIM (hybrid or pure_clip)
python infer.py --model ddim --ddim-mode hybrid \
  --prompt "a solitary stone lighthouse on ocean cliffs, oil painting" \
  --out outputs/ddim.png

# VQGAN + CLIP iterative optimization
python infer.py --model vqgan --loss spherical_cutouts_tv \
  --prompt "a neon cyberpunk alleyway in midnight rain" \
  --out outputs/vqgan.png

# Local masked editing (Blended Latent Diffusion)
python infer.py --model edit \
  --image assets/examples/cottage_orig.png \
  --mask assets/examples/cottage_mask.png \
  --prompt "a dramatic starry aurora borealis night sky" \
  --out outputs/edit.png --evaluate

# Text + Sketch synthesis (ControlNet-Scribble)
python infer.py --model sketch \
  --sketch assets/examples/sketch_cabin.png \
  --prompt "a cozy Scandinavian timber cabin in a snowy pine forest" \
  --out outputs/sketch.png
```

---

## Interactive Web UI & Hugging Face Spaces

```bash
# Local launch (thread-safe model lock + queue concurrency_limit=1)
python app.py

# Or with a public Colab/Gradio share URL
python -m src.ui.app --share
```

All four tabs include one-click `gr.Examples` presets so visitors can test prompt comparison, model/loss arena benchmarking, local masked editing, and sketch-to-image generation immediately. To deploy on **Hugging Face Spaces**, create a new Gradio Space (GPU recommended, e.g., T4 Small or ZeroGPU) and push this repository directly — `app.py` is auto-detected as the entry point.

---

## Reproducing Benchmarks & P2 Extensions

```bash
# End-to-end smoke test on GPU (~5 min on T4)
python experiments/smoke_test.py

# Resumable experiment phases
python experiments/run_all_experiments.py --phase cross_model --resume
python experiments/run_all_experiments.py --phase loss_ablation --resume
python experiments/run_all_experiments.py --phase prompt_ablation --resume
python experiments/run_all_experiments.py --phase guidance_sweep --resume
python experiments/run_all_experiments.py --phase bonus_edit --resume
python experiments/run_all_experiments.py --phase bonus_sketch --resume

# Optional P2 extensions: SDXL-Turbo benchmark & PickScore human preference scoring
python experiments/run_all_experiments.py --phase cross_model_sdxl --resume
python experiments/run_all_experiments.py --phase eval_pickscore --resume

# Regenerate figures & summary_stats.json under results/
python analysis/generate_figures.py
```

---

## Testing & CI

```bash
pytest -v
ruff check .
```

CPU unit tests in `tests/` cover `MakeCutouts` shapes and autograd gradients, analytical values for `cosine_distance_loss` / `spherical_distance_loss` / `total_variation_loss` / `range_loss`, feathered mask compositing, sketch polarity inversion, `PickScore` logit/softmax math, thread-safe `_ModelManager` locking, local/env aesthetic weight resolution, portable path overrides, JSON hygiene, and CLI `--help`.

---

## License

This project is released under the [MIT License](LICENSE).
