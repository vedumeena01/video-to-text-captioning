# Video-to-Text Multimodal Captioning Pipeline 🎥🤖

An end-to-end multimodal deep learning pipeline developed in PyTorch that generates rich natural language captions from video sequences by extracting and fusing spatiotemporal feature embeddings.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌟 Key Highlights & Architecture

The pipeline implements a state-of-the-art dual-backbone encoder coupled with a GPT-style autoregressive Transformer decoder:

1. **Spatial Visual Encoder (ResNet-152):** Extracts dense 2D feature representations across sampled video keyframes, capturing spatial attributes, objects, and scenes.
2. **Temporal Motion Encoder (C3D):** Processes consecutive frame chunks using 3D convolutional kernels to extract temporal motion vectors and action dynamics.
3. **Cross-Modal Fusion Layer:** Merges spatial and temporal feature vectors into a unified, high-density context embedding (512-dim).
4. **GPT-Style Transformer Decoder:** Autoregressively generates syntactically coherent captions using subword tokenization (`tiktoken` / GPT-2 vocab).
5. **Hybrid Loss Function:** Combines Cross-Entropy with Contrastive Loss to maximize visual-textual semantic alignment and penalize hallucinated tokens.

---

## 🏗️ System Architecture

```
[Video Input Stream (16 Keyframes)]
          │
          ├──► Spatial Branch:  ResNet-152 (2D CNN)  ──► 2048-d Spatial Feats ─┐
          │                                                                      ├─► [Cross-Modal Fusion] ──► 512-d Context
          └──► Temporal Branch: C3D (3D CNN)         ──► 4096-d Motion Feats  ─┘            │
                                                                                             ▼
                                                                                   [Transformer Decoder]
                                                                                             │
                                                                                             ▼
                                                                                [Generated Video Caption]
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation
```bash
git clone https://github.com/vedumeena01/video-to-text-captioning.git
cd video-to-text-captioning
pip install torch torchvision torchaudio opencv-python tiktoken tqdm numpy
```

### 2. Running Training / Inference
Open and run `video-to-text.ipynb` in Jupyter Notebook or Google Colab with GPU acceleration enabled.

---

## 📊 Evaluation & Metrics
- **BLEU-4 / METEOR:** Evaluated on benchmark video-caption pairs with contrastive loss alignment.
- **Inference Speed:** Real-time feature extraction pipeline with batch frame caching.

---

## 👤 Author
- **Vedprakash Meena** ([@vedumeena01](https://github.com/vedumeena01))
