# Dual-Calibration TTA for Cross-Subject EEG Fatigue Detection

EEG fatigue classifiers often retain useful ranking information on a new subject while producing systematically shifted scores. A fixed decision threshold can therefore fail even when fatigue-related information remains present.

This repository studies that failure mode and evaluates a lightweight subject-adaptive test-time procedure with two complementary steps:

1. **Source-anchored prototype calibration** updates the class templates with low-entropy samples from the current subject while retaining the source centroids as anchors.
2. **Subject-specific threshold calibration** estimates an unlabeled decision threshold from the adapted score distribution using Otsu's method.

The adaptation does not update the feature extractor or classifier weights and does not use target labels. Target labels are read only after adaptation to compute evaluation metrics.

![Main results](baseline/results/eeg_tta_research/tta_research_summary.png)

## Main results

The hyperparameters selected on the validation subjects were fixed for the three reported subject splits.

| Method | Accuracy | Balanced accuracy | F1 | AUC | Macro-subject F1 |
|---|---:|---:|---:|---:|---:|
| Source RBF | 64.29 ± 5.67% | 62.56 ± 4.11% | 0.571 ± 0.067 | 0.643 ± 0.057 | 0.512 ± 0.098 |
| Prototype calibration | 66.46 ± 4.80% | 64.64 ± 3.51% | 0.607 ± 0.075 | 0.673 ± 0.063 | 0.550 ± 0.098 |
| **Prototype + subject Otsu** | **70.35 ± 4.40%** | **70.73 ± 4.08%** | **0.669 ± 0.050** | **0.673 ± 0.063** | **0.626 ± 0.058** |

These are preliminary results over three random subject splits. A full study should add leave-one-subject-out evaluation, confidence intervals or significance tests, and a strictly online thresholding protocol.

## Data format

The data are not included. Place the locally prepared dataset in `converted_vigilance_realistic/` or pass another directory with `--data_dir`.

Expected files:

```text
converted_vigilance_realistic/
├── eeg_features_vigilance.npy
├── labels_vigilance.npy
├── subjects_vigilance.npy
└── config.json
```

The current experiments expect EEG features with shape `[N, 16, 5, 14, 14]`: samples, temporal frames, frequency bands, height, and width. The configuration identifies the valid electrode positions used by the engineered baseline.

No raw or converted EEG data are tracked by this repository.

## Reproduction

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the baselines and adaptation experiments from the repository root:

```bash
python scripts/svm_vigilance_baseline.py --model rbf
python scripts/compact_vigilance_baselines.py --variants freq_spatial_lstm
python scripts/hybrid_cnn_rbf_baseline.py
python scripts/eeg_tta_research.py
python scripts/eeg_tta_multiseed.py
python scripts/plot_tta_research.py
```

The first three commands also create model files locally. They are deliberately excluded from version control. The adaptation script uses the locally generated hybrid model.

## Repository contents

- `scripts/svm_vigilance_baseline.py`: linear and RBF-SVM baselines using compact temporal statistics.
- `scripts/compact_vigilance_baselines.py`: small temporal, spatial, and frequency-spatial neural baselines.
- `scripts/hybrid_cnn_rbf_baseline.py`: RBF-SVM with optional compact neural features.
- `scripts/eeg_tta_research.py`: threshold baselines, LAME-style output adaptation, neighbor refinement, and source-anchored prototype calibration.
- `scripts/eeg_tta_multiseed.py`: robustness evaluation with fixed TTA hyperparameters.
- `baseline/results/`: machine-readable experiment outputs and the summary figure.
- `docs/figures/`: data, feature, attention, collapse, and training analyses from the development study.
- `docs/research_notes.md`: assumptions, ablations, limitations, and literature links.

## Method scope

The current Otsu implementation uses the complete unlabeled batch of one target subject. It is therefore a transductive, subject-batch TTA method rather than a strictly causal online method. The saved source class centroids are also required, so the method is source-statistics-assisted rather than strictly source-free.
