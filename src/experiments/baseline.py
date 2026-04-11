"""
Baseline experiment: classical ML on acoustic features only.

Pipeline:
  1. Load metadata → split train/val/test
  2. Preprocess audio
  3. Extract acoustic features (MFCC, pitch, spectral, etc.)
  4. Train SVM & Random Forest
  5. Evaluate and log metrics
"""

import logging
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.loader import load_all_datasets, train_val_test_split
from src.data.preprocessing import preprocess
from src.features.acoustic_features import AcousticFeatureExtractor, batch_extract
from src.models.classifier import SKLearnWrapper
from src.models.evaluate import compute_metrics, plot_confusion_matrix, print_metrics
from src.utils.config import get_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def run(config_path: str = "configs/config.yaml") -> dict:
    """
    Run the baseline acoustic-features experiment.

    Returns:
        Dict of evaluation metrics on the test set.
    """
    config = get_config(config_path)
    setup_logging(config.logging.level, config.logging.log_dir)
    logger.info("=== Baseline Experiment (Acoustic Features Only) ===")

    # ── 1. Load data ──
    df = load_all_datasets(
        ravdess_dir=Path(config.data.raw_dir) / "RAVDESS",
        cremad_dir=Path(config.data.raw_dir) / "CREMA-D",
        metadata_cache=config.data.metadata_path,
    )
    train_df, val_df, test_df = train_val_test_split(df, speaker_independent=True)

    # ── 2. Preprocess audio ──
    sr = config.audio.sample_rate
    max_dur = config.audio.max_duration

    def _load_waveforms(subset_df):
        waveforms, labels = [], []
        for _, row in subset_df.iterrows():
            w = preprocess(row["path"], target_sr=sr, max_duration=max_dur)
            if w is not None:
                waveforms.append(w)
                labels.append(row["emotion_id"])
        return waveforms, np.array(labels, dtype=np.int64)

    logger.info("Loading train waveforms...")
    X_train_raw, y_train = _load_waveforms(train_df)
    logger.info("Loading val waveforms...")
    X_val_raw, y_val = _load_waveforms(val_df)
    logger.info("Loading test waveforms...")
    X_test_raw, y_test = _load_waveforms(test_df)

    # ── 3. Extract acoustic features ──
    acfg = config.acoustic_features
    extractor = AcousticFeatureExtractor(
        sr=sr,
        n_mfcc=acfg.n_mfcc,
        n_mels=acfg.n_mels,
        n_fft=acfg.n_fft,
        hop_length=acfg.hop_length,
        include_delta=acfg.include_delta,
        include_delta_delta=acfg.include_delta_delta,
        include_pitch=acfg.include_pitch,
        include_spectral=acfg.include_spectral,
        include_chroma=acfg.include_chroma,
        include_energy=acfg.include_energy,
        include_zcr=acfg.include_zcr,
    )

    logger.info("Extracting acoustic features...")
    X_train = batch_extract(X_train_raw, sr=sr, n_jobs=4)
    X_val = batch_extract(X_val_raw, sr=sr, n_jobs=4)
    X_test = batch_extract(X_test_raw, sr=sr, n_jobs=4)
    logger.info(f"Feature shape: {X_train.shape}")

    # ── 4. Scale features ──
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # ── 5. Train models ──
    results = {}

    for model_name, clf in [
        ("SVM", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True)),
        ("RandomForest", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1)),
    ]:
        logger.info(f"Training {model_name}...")
        wrapper = SKLearnWrapper(clf)
        wrapper.fit(X_train, y_train)

        test_preds = wrapper.predict(X_test)
        test_proba = None
        try:
            test_proba = wrapper.predict_proba(X_test)
        except NotImplementedError:
            pass

        class_names = config.data.class_names
        metrics = compute_metrics(y_test, test_preds, test_proba, class_names)
        print_metrics(metrics, title=f"{model_name} Test Metrics")
        results[model_name] = metrics

        # Save confusion matrix
        plot_confusion_matrix(
            y_test, test_preds, class_names,
            output_path=f"{config.outputs.plots_dir}/baseline_{model_name.lower()}_cm.png",
        )

        # Save model
        save_path = f"{config.outputs.models_dir}/baseline_{model_name.lower()}.joblib"
        wrapper.save(save_path)

    return results


if __name__ == "__main__":
    run()