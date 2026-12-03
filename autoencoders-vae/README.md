# Autoencoders & Variational Autoencoders

A comparative deep learning experiment on Fashion-MNIST, examining the trade-off between reconstruction accuracy and generative sampling through deterministic autoencoders (AE) and variational autoencoders (VAE).

## Objectives

- Compare AE and VAE reconstruction performance across latent dimensions 2, 8, and 32.
- Examine latent distributions and active dimensions.
- Compare generated images using identical samples from a standard normal prior.
- Select reconstruction- and generation-oriented configurations using validation data and evaluate their reconstruction MSE on a held-out test set.

## Dataset and methodology

Fashion-MNIST contains 70,000 grayscale images of clothing and accessories across 10 classes. Each image is 28 × 28 pixels, normalized to [0, 1]. The experiment uses 50,000 training, 10,000 validation, and 10,000 test images. Labels are used for visualization, not training.

Both models use fully connected architectures:

- **Encoder:** 784 flattened pixels → 512 → 256 → latent vector (AE) or posterior mean and log variance (VAE).
- **Decoder:** latent vector → 256 → 512 → 784 sigmoid outputs → 28 × 28 image.
- **Training:** Adam, learning rate 0.001, 20 epochs, batch size 128, seed 42.
- **Loss:** binary cross-entropy for AE; binary cross-entropy plus mean KL divergence divided by 784 for VAE.
- **Evaluation:** pixel-wise reconstruction MSE, unscaled KL per image, parameter count, training time, latent statistics and qualitative image generation. VAE reconstruction uses posterior means to avoid stochastic evaluation noise.

## Validation results

| Model | Latent dim. | Reconstruction MSE ↓ | KL / image | Parameters | Active dims. |
|---|---:|---:|---:|---:|---:|
| AE | 2 | 0.025786 | — | 1,068,306 | 2/2 |
| AE | 8 | 0.012884 | — | 1,071,384 | 8/8 |
| AE | 32 | **0.008214** | — | 1,083,696 | 32/32 |
| VAE | 2 | 0.026182 | 6.603444 | 1,068,820 | 2/2 |
| VAE | 8 | 0.014333 | 12.864028 | 1,073,440 | 7/8 |
| VAE | 32 | 0.013361 | 13.810817 | 1,091,920 | 9/32 |

A latent coordinate is considered active if its variance across validation images exceeds 0.01. For VAE, the criterion is applied to posterior means.

## Selected models: held-out test results

| Configuration | Selection rationale | Validation MSE | Test MSE |
|---|---|---:|---:|
| AE-32 | Lowest validation reconstruction error | 0.008214 | 0.008316 |
| VAE-8 | Compact latent representation and recognizable prior samples | 0.014333 | 0.014489 |

## Key findings

- AE achieves lower reconstruction MSE than VAE at every matched latent dimension in this experiment.
- VAE produces more recognizable images from standard normal samples in the qualitative comparison.
- Increasing latent dimensionality from 8 to 32 reduces MSE by approximately 36% for AE and 7% for VAE.
- Only 9 of 32 posterior-mean dimensions in VAE-32 are active under the selected threshold, indicating underused latent capacity by this diagnostic.
- The selected VAE-8 offers a compact generation-oriented compromise; its generation quality was not established using a quantitative metric.

## Limitations

The experiment uses one random seed and a fixed training budget. Reconstruction MSE does not measure perceptual quality, generation is assessed qualitatively using 16 shared random vectors per latent dimension, and active dimensions are defined by a heuristic threshold. Actual storage compression ratios were not measured. Training times and exact results may vary with hardware and software versions.

## Reproducing the experiment

Use a Python environment with the TensorFlow backend for Keras 3 (Python 3.11 is a suggested starting point). A GPU is optional but recommended for faster training. Keras automatically downloads Fashion-MNIST on the first run; no API key or manual dataset download is required.

From this directory:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open [`autoencoders-vae.ipynb`](./autoencoders-vae.ipynb), select the Python kernel associated with the installed environment, and run all cells from top to bottom. In Google Colab, a GPU runtime is recommended.

The notebook includes the original recorded outputs, including training logs, tables, and plots. The English edition preserves the experiment rather than reporting a new run. The dependency list specifies compatible major library generations, not an exact lockfile of the original environment. If the experiment is rerun, update any numerical observations and README results that change.

## Project files

- [`autoencoders-vae.ipynb`](./autoencoders-vae.ipynb): full experiment, implementation, saved outputs, and analysis.
- [`requirements.txt`](./requirements.txt): Python dependencies.
