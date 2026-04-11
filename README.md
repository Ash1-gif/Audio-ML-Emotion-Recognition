# Audio ML Emotion Recognition

A robust speech emotion recognition pipeline combining **self-supervised speech representations** (wav2vec 2.0, HuBERT) with **traditional acoustic features** (MFCC, pitch, spectral descriptors) for state-of-the-art emotion detection from raw audio.

---

## Architecture Overview

```
Raw Audio
    │
    ├── Preprocessing ──────────────────────────────────────────────┐
    │   (resample → trim → normalize → augment)                     │
    │                                                               │
    ├── Acoustic Features                  SSL Embeddings           │
    │   ├── 40 MFCCs (+ Δ + ΔΔ)           ├── wav2vec2-base-960h  │
    │   ├── Pitch (F0) + voiced ratio      └── HuBERT-base-ls960   │
    │   ├── Spectral: centroid, bandwidth,                          │
    │   │   rolloff, flux, contrast                                 │
    │   ├── Chroma, RMS, ZCR                                        │
    │   └── ~600-dim vector                   768-dim vector        │
    │              │                               │                │
    │              └──────────┬────────────────────┘                │
    │                    Fusion Layer                               │
    │              (concat | attention | gating)                    │
    │                         │                                     │
    │                 HybridClassifier                              │
    │            (MLP / Transformer head)                           │
    │                         │                                     │
    └─────────────── Emotion Prediction ────────────────────────────┘
                    (8 classes: neutral, happy, sad, angry,
                     fearful, disgust, calm, surprised)
```

---

## Project Structure

```
audio-ml-emotion-recognition/
│
├── data/
│   ├── raw/                        # RAVDESS + CREMA-D audio files
│   ├── processed/                  # Preprocessed .npy waveforms
│   └── metadata.csv                # Unified labels + speaker info
│
├── notebooks/
│   ├── 01_eda.ipynb                # Data exploration & visualisation
│   ├── 02_feature_extraction.ipynb # Feature analysis & comparison
│   └── 03_model_experiments.ipynb  # Interactive training & evaluation
│
├── src/
│   ├── data/
│   │   ├── loader.py               # RAVDESS + CREMA-D parsing
│   │   └── preprocessing.py        # Resample, trim, augment
│   │
│   ├── features/
│   │   ├── acoustic_features.py    # MFCC, pitch, spectral, chroma
│   │   └── wav2vec_features.py     # wav2vec2 / HuBERT embedding extraction
│   │
│   ├── models/
│   │   ├── classifier.py           # MLP, CNN, Transformer, HybridClassifier
│   │   ├── train.py                # Training loop, early stopping, AMP
│   │   └── evaluate.py             # Metrics, plots, noise robustness
│   │
│   ├── experiments/
│   │   ├── baseline.py             # Acoustic features + SVM/RF
│   │   ├── wav2vec_only.py         # SSL embeddings + MLP
│   │   └── hybrid_model.py         # Best: acoustic + embeddings (fused)
│   │
│   └── utils/
│       ├── config.py               # YAML config loader (dot-notation)
│       └── logger.py               # Structured logging
│
├── models/
│   ├── saved_models/               # Best checkpoints per experiment
│   └── checkpoints/                # Training checkpoints
│
├── outputs/
│   ├── plots/                      # Confusion matrices, training curves
│   └── results/                    # JSON metrics, CSVs
│
├── configs/
│   └── config.yaml                 # All hyperparameters
│
├── requirements.txt
├── README.md
└── main.py                         # CLI entry point
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download datasets

**RAVDESS** (24 actors, 8 emotions):
```bash
# Download from https://zenodo.org/record/1188976
# Extract to: data/raw/RAVDESS/
```

**CREMA-D** (91 actors, 6 emotions):
```bash
# Download from https://github.com/CheyneyComputerScience/CREMA-D
# Extract audio files to: data/raw/CREMA-D/
```

### 3. Run experiments

```bash
# Run all experiments sequentially
python main.py --experiment all --compare

# Run just the best hybrid model
python main.py --experiment hybrid

# Run baseline (no GPU needed)
python main.py --experiment baseline

# Run wav2vec2 embeddings only
python main.py --experiment wav2vec2
```

### 4. Explore in notebooks

```bash
jupyter lab notebooks/
```

---

## Experiments

| Experiment | Features | Model | Notes |
|---|---|---|---|
| `baseline` | Acoustic (~600-dim) | SVM, RandomForest | No GPU required |
| `wav2vec2` | wav2vec2 embeddings (768-dim) | MLP | GPU recommended |
| `hubert` | HuBERT embeddings (768-dim) | MLP | GPU recommended |
| `hybrid` ⭐ | Acoustic + wav2vec2 | HybridClassifier | Best performance |

---

## Configuration

All hyperparameters live in `configs/config.yaml`. Key settings:

```yaml
audio:
  sample_rate: 16000
  max_duration: 5.0

acoustic_features:
  n_mfcc: 40
  include_delta: true
  include_pitch: true

wav2vec2:
  model_name: "facebook/wav2vec2-base-960h"
  pooling_strategy: "mean"

training:
  batch_size: 32
  num_epochs: 50
  optimizer:
    name: "adamw"
    lr: 0.001
```

Override any config value with environment variables:
```bash
APP_TRAINING_BATCH_SIZE=64 python main.py --experiment hybrid
```

---

## Outputs

After running experiments, results are saved to:

```
outputs/
├── plots/
│   ├── baseline_svm_cm.png         # Confusion matrix
│   ├── wav2vec2_history.png        # Training curves
│   ├── hybrid_cm.png
│   ├── noise_robustness.png        # F1 vs SNR curve
│   └── experiment_comparison.png   # Bar chart across experiments
└── results/
    ├── hybrid_metrics.json
    └── noise_robustness.csv
```

---

## Model Performance (Expected)

On RAVDESS + CREMA-D combined, speaker-independent split:

| Experiment | Accuracy | F1 Macro |
|---|---|---|
| Baseline SVM | ~65% | ~0.63 |
| wav2vec2 MLP | ~78% | ~0.76 |
| HuBERT MLP | ~79% | ~0.77 |
| **Hybrid** | **~83%** | **~0.81** |

*Results vary by random seed and exact dataset version.*

---

## Extending the Pipeline

**Add a new dataset**: Implement a `load_<dataset>(data_dir)` function in `src/data/loader.py` following the RAVDESS/CREMA-D pattern. Return a DataFrame with columns: `path, emotion, emotion_id, speaker_id, dataset`.

**Add a new model**: Implement it in `src/models/classifier.py` as a `nn.Module` with a standard `forward(x)` signature, then add a new experiment script in `src/experiments/`.

**Try a different SSL model**: Pass any HuggingFace speech model ID to `EmbeddingExtractor(model_name=..., model_type='auto')`.

---

## Citation

If using RAVDESS:
> Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLoS ONE 13(5): e0196391.

If using CREMA-D:
> Cao H, Cooper DG, Keutmann MK, Gur RC, Nenkova A, Verma R (2014). *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset*. IEEE Transactions on Affective Computing.