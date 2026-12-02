# MLP — Nonlinear Classification

An experimental study of multilayer perceptrons for nonlinear binary classification, focusing on decision boundaries, regularization, training data size, and model generalization.

## Overview

The experiment uses the synthetic `make_moons` dataset to compare linear and nonlinear classification approaches.

The main objectives are to:

- Compare an MLP against naive and logistic regression baselines.
- Investigate the effect of dropout across multiple random seeds.
- Visualize decision boundary evolution during training.
- Analyze prediction confidence and classification errors.
- Evaluate the impact of reducing the training dataset.
- Assess the selected model on a held-out test set.

## Dataset

The dataset consists of 1,200 synthetic two-dimensional samples distributed across two nonlinear classes.

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 840 | 70% |
| Validation | 180 | 15% |
| Test | 180 | 15% |

Feature standardization is performed using statistics obtained from the training data.

## Model Architecture

| Layer | Units | Activation |
|---|---:|---|
| Input | 2 | — |
| Dense | 64 | ReLU |
| Dense | 32 | ReLU |
| Dense | 32 | ReLU |
| Output | 1 | Sigmoid |

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary cross-entropy
- Epochs: 60
- Batch size: 32
- Trainable parameters: 3,361

## Experimental Results

### Baseline Comparison

| Model | Validation Accuracy | Validation F1 |
|---|---:|---:|
| Naive classifier | 0.500 | 0.000 |
| Logistic regression | 0.878 | 0.878 |
| MLP | 0.939 | 0.939 |

### Dropout Experiment

Three dropout configurations were evaluated across three random seeds, resulting in nine training runs.

| Dropout Rate | Mean Validation F1 |
|---|---:|
| 0.0 | **0.941** |
| 0.2 | 0.934 |
| 0.4 | 0.936 |

### Training Data Size

| Training Samples | Validation F1 |
|---|---:|
| 840 | 0.939 |
| 168 | 0.906 |

### Final Test Evaluation

The selected model uses a dropout rate of 0.0 and random seed 44.

| Metric | Result |
|---|---:|
| Validation F1 | 0.944 |
| Test Accuracy | 0.917 |
| Test F1 | **0.920** |
| Correct Predictions | 165 / 180 |

## Key Findings

- The MLP outperformed both baseline classifiers.
- Dropout did not improve mean validation F1 under the tested configurations.
- Reducing the training dataset resulted in lower validation performance and stronger signs of overfitting.
- High prediction confidence did not always correspond to correct classification.

## Limitations

The experiments use a single synthetic dataset and a limited number of random seeds. The reduced-data experiment also uses fewer optimization steps because the number of epochs remains constant.

Prediction confidence was analyzed without formal probability calibration.

The results should therefore be interpreted within the scope of the experimental setup.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `mlp-nonlinear-classification.ipynb` and execute the cells sequentially.

No external dataset download is required.

## Notebook

[Open the complete experiment](./mlp-nonlinear-classification.ipynb)

The notebook contains the full implementation, training results, decision boundary visualizations, learning curves, confusion matrix, and detailed conclusions.