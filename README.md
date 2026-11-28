# Fake Dataset Factory

### Synthetic Medical Chest X-Ray Generation — CSET419 GenAI Project

[![Kaggle](https://img.shields.io/badge/Kaggle-lakshyarathi-blue?logo=kaggle)](https://www.kaggle.com/lakshyarathi)
[![Dataset](https://img.shields.io/badge/Dataset-lungpp-success?logo=kaggle)](https://www.kaggle.com/datasets/lakshyarathi/lungpp)
[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5.50-orange?logo=gradio)](https://gradio.app/)

**Live app:** [https://lakshyalol-fake-dataset-factory.hf.space](https://lakshyalol-fake-dataset-factory.hf.space)

> Generate labeled synthetic chest X-rays using 6 generative architectures spanning 2014–2022.
> Evaluate each model individually. Export a usable dataset. Compare them honestly.

---

## Overview

Real chest X-ray data is expensive, private, and class-imbalanced.
This tool generates synthetic labeled chest X-ray images using multiple generative AI approaches — and then actually measures if the synthetic data is any good.

**Input:** Pick a model, pick a class (Normal / Pneumonia), pick how many images
**Output:** `images/` + `labels.csv` + `metrics.json` — ready to plug into any classifier

---

## Features

- **6 Generation Engines** — Stable Diffusion, DCGAN, WGAN-GP, VQ-VAE, DDPM, Flow Matching v2
- **Domain-Adapted FID** — Uses torchxrayvision DenseNet121 features instead of ImageNet Inception V3
- **Proxy TSTR Evaluation** — Measures whether synthetic images carry medically plausible features
- **Interactive Gradio UI** — Compare models, generate controlled-size batches, download as ZIP
- **Auto-Detection** — App auto-detects which model checkpoints are available
- **HuggingFace Integration** — Missing checkpoints are downloaded on-demand from HuggingFace Hub

---

## Architecture

![Architecture](arch_new.svg)

---

## The 6 Models

| Model | Year | What Makes It Different |
|---|---|---|
| Stable Diffusion | 2022 | prompt-based img2img, no training needed |
| DCGAN | 2014 | baseline GAN, BCE loss |
| WGAN-GP | 2017 | stable GAN, Wasserstein + gradient penalty |
| VQ-VAE | 2017 | discrete codebook, sharper than vanilla VAE |
| DDPM | 2020 | diffusion model, strong quality |
| Flow Matching v2 | 2022 | **best quality** — attention UNet + EMA + adaptive ODE |

Each model trained on the same dataset. Same evaluation. Apples to apples (except SD — documented).

---

## Results

| Model | Year | FID ↓ | TSTR ↑ | Notes |
|---|---|---|---|---|
| **Flow Matching v2** | 2022 | **6.20** | 100% | 🥇 Best — attention + EMA + 100 epochs |
| DDPM | 2020 | 8.96 | 100% | 🥈 Diffusion baseline |
| WGAN-GP | 2017 | 11.10 | 100% | 🥉 Stable GAN training |
| DCGAN | 2014 | 15.24 | 100% | Strong baseline |
| VQ-VAE | 2017 | 46.59 | 100% | No PixelCNN prior* |
| Stable Diffusion | 2022 | 94.71 | 100% | img2img mode** |

\* VQ-VAE uses random codebook sampling — proper generation requires PixelCNN prior on learned indices.

\*\* SD img2img uses real images as input, not pure noise. High FID reflects different input distribution by design.

### FID Comparison

![FID Comparison](notebooks/outputs/fid_comparison.png)

### Generated Samples

![Samples Comparison](notebooks/outputs/samples_comparison.png)

### Flow Matching v2 (Best Model)

![Flow Matching v2 Samples](notebooks/outputs/06_flow_matching_v2/generated_samples.png)

---

## Evaluation

**Domain-adapted FID** — DenseNet121 features from `torchxrayvision` instead of Inception V3 (trained on ImageNet). Medically meaningful comparison.

**Proxy TSTR** — generated images scored by pretrained torchxrayvision classifier. `Lung Opacity > 0.5` = synthetic image carries medically plausible features. Lung Opacity used over strict Pneumonia label because generative models learn visual patterns, not clinical diagnoses.

```python
import torchxrayvision as xrv
model = xrv.models.DenseNet(weights="densenet121-res224-all")
# pretrained on NIH + CheXpert + MIMIC + OpenI + Kaggle
```

---

## Technologies Used

- **Python 3.10**
- **PyTorch 2.5** — Deep learning framework
- **Gradio 5.50** — Interactive web UI
- **HuggingFace Diffusers** — Stable Diffusion & DDPM pipelines
- **torchxrayvision** — Domain-specific medical image evaluation
- **torchdiffeq** — ODE solver for Flow Matching
- **scipy** — FID computation
- **NumPy / Pillow** — Image processing

---

## Dataset

**Source:** [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kaggle, free)

**Preprocessed:** [lakshyarathi/lungpp](https://www.kaggle.com/datasets/lakshyarathi/lungpp) (64×64 grayscale, ready to use)

```
chest_xray/
  train/
    NORMAL/      1341 images
    PNEUMONIA/   3875 images
  test/
    NORMAL/       234 images   ← TSTR testing
    PNEUMONIA/    390 images
```

---

## Project Structure

```
fake-dataset-factory/
├── app.py                          ← Main application (Gradio UI + models + evaluation)
├── ui.py                           ← Compact UI module
├── deploy_hf.py                    ← HuggingFace Spaces deployment script
├── requirements.txt                ← Python dependencies
├── .gitignore
├── README.md
├── arch.md                         ← Architecture documentation
├── arch.svg / arch_new.svg         ← Architecture diagrams
├── space_README.md                 ← HuggingFace Space README
├── data/
│   ├── prepare.ipynb               ← Dataset preprocessing notebook
│   ├── normal/                     ← 1341 preprocessed 64×64 images
│   └── pneumonia/                  ← 3875 preprocessed 64×64 images
├── chest_xray/                     ← Original dataset (train/test/val splits)
├── notebooks/
│   ├── 01_stable_diffusion.ipynb
│   ├── 02_dcgan.ipynb
│   ├── 03_wgan_gp.ipynb
│   ├── 04_vqvae.ipynb
│   ├── 05_ddpm.ipynb
│   ├── 06_flow_matching.ipynb
│   ├── 06_flow_matching_v2.ipynb   ← Best model (FID 6.20)
│   ├── 07_comparison.ipynb
│   ├── local/                      ← Local execution variants
│   └── outputs/                    ← Generated images, metrics, checkpoints
│       ├── 01_stable_diffusion/
│       ├── 02_dcgan/
│       ├── 03_wgan_gp/
│       ├── 04_vqvae/
│       ├── 05_ddpm/
│       ├── 06_flow_matching/
│       ├── 06_flow_matching_v2/
│       ├── combined_metrics.json
│       ├── fid_comparison.png
│       └── samples_comparison.png
└── Reports/
    ├── PROJECT_REPORT.md
    ├── Report.docx
    └── FakeDatasetFactory_Presentation.pptx
```

---

## Installation

### Prerequisites

- Python 3.10 (recommended)
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/Laksh-ya/Fake-Dataset-Factory.git
cd Fake-Dataset-Factory

# Install dependencies
pip install -r requirements.txt
```

> **Note:** PyTorch (~200 MB) and other ML libraries will be downloaded. GPU recommended but not required.

---

## How to Run Locally

```bash
python app.py
```

The Gradio interface will launch at `http://localhost:7860`.

**First run notes:**
- If model checkpoints are not present locally, the app will download them from HuggingFace Hub (~100 MB per model).
- DCGAN is the fastest model for a quick test.
- Stable Diffusion requires downloading the full SD 1.5 model (~4 GB) on first use.

---

## How to Deploy on HuggingFace Spaces

1. Create a new Space on [HuggingFace](https://huggingface.co/new-space) with Gradio SDK.
2. Upload `app.py`, `ui.py`, `requirements.txt`, and `space_README.md` (as `README.md`).
3. Upload the `notebooks/outputs/01_stable_diffusion/metrics.json` file.
4. Set the `WEIGHTS_REPO_ID` environment variable to your model weights repository.
5. The app will auto-download checkpoints from the weights repository.

Alternatively, run the deployment script:

```bash
# Set your HuggingFace token
export HF_TOKEN=your_token_here

# Run automated deployment
python deploy_hf.py
```

---

## Screenshots

The app provides three tabs:

1. **Generate** — Configure model, class, batch size, and quality preset
2. **Compare Models** — Side-by-side model cards with FID benchmarks
3. **How It Works** — Pipeline explanation and responsible use notes

---

## Model & Dataset Information

### Model Weights

Trained checkpoints are stored on HuggingFace Hub at [`lakshyalol/fake-dataset-factory-weights`](https://huggingface.co/lakshyalol/fake-dataset-factory-weights).

| Model | Checkpoint | Epochs |
|---|---|---|
| DCGAN | `checkpoint_epoch_50.pt` | 50 |
| WGAN-GP | `checkpoint_epoch_50.pt` | 50 |
| VQ-VAE | `checkpoint_epoch_50.pt` | 50 |
| DDPM | `checkpoint_epoch_50.pt` | 50 |
| Flow Matching v2 | `checkpoint_epoch_100.pt` | 100 |

### Training Platform

- **GPU:** Kaggle T4 (free tier, 30hr/week)
- **Training time:** 10–30 minutes per model
- **Total cost:** ₹0

---

## References

- WGAN-GP on chest X-rays: MDPI 2023
- VQ-VAE on CheXpert: [kamenbliznashki/generative_models](https://github.com/kamenbliznashki/generative_models)
- Flow Matching for medical imaging: [arxiv 2503.00266](https://arxiv.org/abs/2503.00266) (March 2025)
- torchxrayvision: [mlmed/torchxrayvision](https://github.com/mlmed/torchxrayvision)

---

## License

This project is for educational and research purposes (CSET419 coursework, Bennett University).
Synthetic outputs are **not medical diagnoses** and must not be used for clinical decision-making.

---
