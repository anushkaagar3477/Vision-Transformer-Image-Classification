# Vision Transformer (ViT) Image Classifier — From Scratch in PyTorch

A from-scratch implementation of the **Vision Transformer (ViT)** architecture in PyTorch, trained on a custom binary image classification task (daisy vs. dandelion). The model architecture faithfully follows the original [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929) paper (Dosovitskiy et al., 2020).

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Setup & Usage](#setup--usage)
- [Training](#training)
- [Results](#results)
- [Inference](#inference)

---

## Overview

This project builds a ViT-Base model from scratch — no pretrained weights — and fine-tunes it for a 2-class flower classification problem. The goal is to understand the internals of Vision Transformers by implementing each component explicitly:

- Patch Embedding via a strided `Conv2d`
- Learnable class and position embeddings
- Multi-Head Self-Attention (MSA) blocks
- MLP blocks with GELU activation
- A stacked Transformer Encoder

---

## Architecture

The model follows ViT-Base hyperparameters from Table 1 of the paper:

| Component | Value |
|---|---|
| Input image size | 224 × 224 |
| Patch size | 16 × 16 |
| Number of patches | 196 |
| Embedding dimension | 768 |
| Transformer layers | 12 |
| Attention heads | 12 |
| MLP size | 3072 |
| MLP dropout | 0.1 |
| Embedding dropout | 0.1 |

**Data flow:**

```
Image (3×224×224)
    → Patch Embedding (196 patches × 768-dim)
    → Prepend class token → 197 × 768
    → Add position embedding
    → Embedding Dropout
    → 12× Transformer Encoder Block
        ├── LayerNorm → Multi-Head Self-Attention → Residual
        └── LayerNorm → MLP (GELU) → Residual
    → Classifier head (class token at index 0)
    → Logits (num_classes)
```

---

## Project Structure

```
.
├── colab_notebook.ipynb        # End-to-end training notebook (Google Colab)
├── vit_transformer_module.py   # Full ViT architecture implementation
│   ├── PatchEmbedding
│   ├── MultiheadSelfAttentionBlock
│   ├── MLPBlock
│   ├── TransformerEncoderBlock
│   └── ViT
├── engine.py                   # Training and evaluation loop utilities
│   ├── train_step()
│   ├── test_step()
│   └── train()
├── helper_functions.py         # Plotting and inference utilities
│   ├── plot_loss_curves()
│   └── pred_and_plot_image()
└── README.md
```

---

## Dataset

The notebook expects a custom dataset organised in `ImageFolder` format:

```
custom_dataset/
├── train/
│   ├── daisy/
│   └── dandelion/
└── test/
    ├── daisy/
    └── dandelion/
```

Images are resized to **224 × 224** and converted to tensors. Update `train_dir` and `test_dir` in the notebook to point to your dataset location.

---

## Requirements

- Python 3.10+
- PyTorch 2.5.1 (with CUDA 12.1 recommended)
- torchvision
- matplotlib
- tqdm
- Pillow

Install dependencies:

```bash
pip install torch torchvision tqdm matplotlib pillow
```

---

## Setup & Usage

### Google Colab (recommended)

1. Mount your Google Drive and place the project folder at `MyDrive/AI_demos/`.
2. Place your dataset at `MyDrive/AI_demos/custom_dataset/`.
3. Open `colab_notebook.ipynb` in Colab, enable a **GPU runtime** (T4 or better), and run all cells.

### Local

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install torch torchvision tqdm matplotlib pillow
```

Then run the notebook with Jupyter or adapt the training script as needed.

---

## Training

Training is driven by `engine.train()`, which loops through `train_step()` and `test_step()` for a given number of epochs.

Key hyperparameters used (from ViT paper, Table 3):

| Hyperparameter | Value |
| Optimizer      | Adam |
| Learning rate  | 3e-3 |
| Betas          | (0.9, 0.999) |
| Weight decay   | 0.3 |
| Loss function  | CrossEntropyLoss |
| Batch size     | 32 |
| Epochs         | 10 |

The trained model's `state_dict` is saved to disk after training:

```python
torch.save(vit.state_dict(), 'vit_trained_model.pth')
```

---

## Results

Training a ViT-Base from scratch on a small custom dataset for 10 epochs (no pretrained weights):

| Epoch | Train Loss | Train Acc | Test Loss | Test Acc |
|---    |---|---|---|---|
| 1     | 2.1540     | 50.96%    | 1.1349    | 59.90% |
| 2     | 0.8195     | 51.92%    | 0.6789    | 59.90% |
| 5     | 0.6956     | 51.68%    | 0.7523    | 40.10% |
| 10    | 0.7288     | 49.28%    | 0.8503    | 40.10% |

> **Note:** ViT models are data-hungry and generally require either large datasets or pretrained weights (transfer learning) to converge well. Training from scratch on a small dataset is expected to underperform — this project is intended as a learning exercise to understand the architecture. For production use, consider loading pretrained ViT weights from `torchvision.models` or HuggingFace Transformers.

---

## Inference

Use `pred_and_plot_image()` from `helper_functions.py` to run inference on a single image:

```python
from helper_functions import pred_and_plot_image

pred_and_plot_image(
    model=vit,
    image_path="path/to/your/image.jpg",
    class_names=class_names   # e.g. ['daisy', 'dandelion']
)
```

This will display the image with its predicted class label and confidence score.

---

## References

- Dosovitskiy, A., et al. (2020). [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [learnpytorch.io](https://www.learnpytorch.io/)