# MNIST Diffusion Model

A PyTorch implementation of a **Denoising Diffusion Probabilistic Model (DDPM)** for generating MNIST digits. The model learns to reverse a gradual noising process, starting from pure noise and iteratively denoising to produce realistic handwritten digits.

## Overview

This project implements the core components of diffusion-based generative modeling:

- **Forward process**: Gradually adds Gaussian noise to images over 1000 timesteps
- **Reverse process**: A UNet predicts the noise at each step, enabling iterative denoising from random noise to coherent images
- **Architecture**: UNet with self-attention layers and time-step embeddings

## Project Structure

```
diffusion_project/
├── diffusion.py    # Diffusion process (noising schedule, forward/reverse sampling)
├── unet.py         # UNet architecture with time embeddings and self-attention
├── modules.py      # Building blocks: DoubleConv, Down, Up, SelfAttention
├── train.py        # Training script
├── inference.py    # Generate new images from a trained model
├── utils.py        # Data loading (MNIST) and image utilities
├── data/           # MNIST dataset (auto-downloaded)
├── models/         # Saved checkpoints (ckpt.pt)
└── results/        # Output images
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- matplotlib
- tqdm

Install with pip:

```bash
pip install torch torchvision matplotlib tqdm
```

## Usage

### Training

Train the model on MNIST. Default settings: batch size 12, image size 64×64, 1 epoch. Training runs on MPS (Apple Silicon) if available, otherwise CPU.

```bash
python train.py
```

Checkpoints are saved to `models/ckpt.pt` after each epoch.

### Inference

Generate 9 MNIST-style images from the trained model:

```bash
python inference.py
```

Make sure `models/ckpt.pt` exists (run training first if needed). The script displays a 3×3 grid of generated digits.

## How It Works

1. **Training**: For each image, a random timestep \( t \) is sampled. The image is noised to level \( t \), and the UNet learns to predict the added noise.

2. **Sampling**: Start with random noise. For each step from \( t = 999 \) down to 1, the model predicts the noise, subtracts it, and (for \( t > 1 \)) adds a small amount of stochasticity. The result converges to plausible MNIST digits.

The noise schedule uses a linear beta schedule from \( 10^{-4} \) to \( 0.02 \) over 1000 steps, following the DDPM formulation.

## Model Architecture

- **UNet**: Encoder–decoder with skip connections
- **Time embeddings**: MLP projects timestep into a 256-dim vector, injected into the bottleneck
- **Self-attention**: Applied at multiple resolutions to capture long-range dependencies

## License

MIT
