# Person Detection with D-FINE

A comparison of three pretrained D-FINE object detectors (Nano, Small and Medium), focusing on person detection, confidence thresholds and inference latency.

## Objectives

- Compare detection quality and latency across three model sizes.
- Evaluate five confidence thresholds and select configurations using validation F1.
- Evaluate the selected configurations on a separate test subset.
- Analyze false positives, false negatives and annotations missed by all three models.

## Dataset and methodology

The experiment uses 400 images sampled from COCO val2017, with 1,042 person annotations. Images with crowd-person annotations are excluded.

| Split | Images | With person annotations | Without person annotations | Person annotations |
|---|---:|---:|---:|---:|
| Validation | 200 | 160 | 40 | 543 |
| Test | 200 | 160 | 40 | 499 |

- **Models:** COCO-pretrained D-FINE Nano, Small and Medium, loaded through KerasHub. No training or fine-tuning is performed.
- **Input:** RGB images resized to 640 × 640.
- **Confidence thresholds:** 0.25, 0.40, 0.50, 0.60 and 0.75.
- **Matching:** greedy one-to-one matching at IoU ≥ 0.50.
- **Evaluation:** precision, recall, F1, matched IoU, parameter count, median detector latency and negative-image alarm rate.
- **Random seed:** 42 for image sampling.

## Validation results

Each model achieves its highest validation F1 at confidence 0.50 among the five tested thresholds.

| Model | Parameters | F1 | Median latency | Estimated FPS |
|---|---:|---:|---:|---:|
| Nano | 3.79M | 0.7731 | 40.52 ms | 24.68 |
| Small | 10.33M | 0.8066 | 48.63 ms | 20.56 |
| Medium | 19.62M | **0.8223** | 64.08 ms | 15.61 |

The full threshold comparison is available in the notebook. None of the tested configurations meets the validation target of 25 estimated FPS.

## Test results

The confidence threshold selected on validation (0.50 for all variants) is used unchanged on the test subset.

| Model | Precision | Recall | F1 | Median latency | Estimated FPS |
|---|---:|---:|---:|---:|---:|
| Nano | 0.8308 | 0.7575 | 0.7925 | 39.73 ms | 25.17 |
| Small | 0.8036 | 0.8036 | 0.8036 | 48.07 ms | 20.80 |
| Medium | 0.8330 | 0.8497 | **0.8413** | 64.63 ms | 15.47 |

## Key findings

- Medium achieves the highest test F1 and recall among the three models.
- Nano has the lowest measured latency. Its test FPS estimate is slightly above 25, but it does not meet that target on validation.
- Increasing the confidence threshold improves precision at the cost of recall in the tested configurations.
- At confidence 0.25, all three models miss 36 of 543 validation annotations. The median relative box area of these annotations is about nine times smaller than that of annotations matched by at least one model.

## Limitations

The experiment uses one small sample of COCO val2017, a fixed IoU threshold and five confidence thresholds. The results are not official COCO AP/mAP scores. Missing annotations may affect false-positive counts. The validation and test subsets do not measure performance on an independent external dataset.

Latency was recorded in one environment (the original Colab metadata reports a T4 GPU). Estimated FPS is calculated from median detector latency and excludes image loading, resizing and video pipeline overhead. Shared misses are descriptive; no significance tests or repeated sampling runs were performed.

## Reproducing the experiment

Use a Python environment with TensorFlow and Keras 3. A GPU is recommended. In Google Colab, select a GPU runtime and run the notebook cells in order. For a local environment, run from this directory:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open [`object-detection-dfine.ipynb`](./object-detection-dfine.ipynb) and select the installed Python kernel. Internet access and disk space are required for automatic downloads of COCO data and pretrained model assets. No API key is required by the notebook.

The notebook preserves the original recorded numerical results and statistical plots. Exact original dependency versions were not recorded. The edited notebook has not been rerun end-to-end; the dependency list is not a verified lockfile. Results and latency may differ on reruns.

## Data and model sources

- [COCO dataset](https://cocodataset.org/) ([terms of use](https://cocodataset.org/dataset/termsofuse.htm)): annotations are CC BY 4.0; individual image rights must be respected.
- [KerasHub D-FINE](https://keras.io/keras_hub/api/models/d_fine/d_fine_object_detector/): pretrained model presets.

Source photographs and model weights are not included. Photo outputs are disabled by default; `SHOW_EXAMPLE_IMAGES` can be enabled for local inspection subject to image-specific rights. Do not commit generated photo outputs or downloaded data.

## Project files

- [`object-detection-dfine.ipynb`](./object-detection-dfine.ipynb): implementation, saved results, plots and analysis.
- [`requirements.txt`](./requirements.txt): Python dependencies.

This project was developed as part of my Computer Science studies at the Polish-Japanese Academy of Information Technology (PJAIT).
