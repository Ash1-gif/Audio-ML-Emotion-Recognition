import os
import yaml
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import time

from src.utils.config import get_config
from src.utils.log import setup_logging
from src.data.loader import load_all_datasets, train_val_test_split
from src.features.acoustic_features import batch_extract
import logging

logger = logging.getLogger(__name__)


def train_model(X_train, y_train):
    """
    Train SVM on acoustic features
    """
    logger.info("Training SVM classifier...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    model.fit(X_train_scaled, y_train)

    return model, scaler


def evaluate_model(model, scaler, X_test, y_test):
    """
    Evaluate model and return metrics
    """
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"F1 Macro: {f1_macro:.4f}")
    logger.info(f"F1 Weighted: {f1_weighted:.4f}")
    logger.info("\nClassification Report:\n" + classification_report(y_test, y_pred))

    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}


def run(config_path: str = "configs/config.yaml") -> dict:
    """
    Run the baseline acoustic-features experiment.
    """
    # Load config manually for max_samples
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    config = get_config(config_path)
    setup_logging(config.logging.level, config.logging.log_dir)
    logger.info("=== Baseline Experiment (Acoustic Features Only) ===")

    # Load data
    start_time = time.time()
    df = load_all_datasets(config.data.raw_dir)
    train_df, val_df, test_df = train_val_test_split(df)
    train_files = train_df.path.tolist()
    val_files = val_df.path.tolist()
    test_files = test_df.path.tolist()

    # FORCED SUBSET FOR TESTING - Uses max_samples from config.yaml
    max_samples = cfg.get("data", {}).get("max_samples", None)
    if max_samples:
        max_samples = int(max_samples)
        train_files = train_files[: int(max_samples * 0.7)]
        val_files = val_files[: int(max_samples * 0.15)]
        test_files = test_files[: int(max_samples * 0.15)]
        logger.info(
            f"Using subset: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}"
        )

    logger.info("Loading train waveforms and extracting features...")
    X_train, y_train = batch_extract(train_files, config.audio.sample_rate)

    logger.info("Loading val waveforms and extracting features...")
    X_val, y_val = batch_extract(val_files, config.audio.sample_rate)

    logger.info("Loading test waveforms and extracting features...")
    X_test, y_test = batch_extract(test_files, config.audio.sample_rate)

    # Combine train + val for final training
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.hstack([y_train, y_val])

    # Train
    model, scaler = train_model(X_train_full, y_train_full)

    # Save model
    os.makedirs("outputs/models", exist_ok=True)
    joblib.dump(model, "outputs/models/baseline_svm.joblib")
    joblib.dump(scaler, "outputs/models/baseline_scaler.joblib")
    logger.info("Saved model to outputs/models/baseline_svm.joblib")

    # Evaluate
    logger.info("Evaluating on test set...")
    metrics = evaluate_model(model, scaler, X_test, y_test)

    end_time = time.time()
    logger.info(f"Total time: {end_time - start_time:.2f} seconds")

    # Print final table
    print("\n" + "=" * 65)
    print(f"{'Experiment':<20} {'Accuracy':<10} {'F1 Macro':<10} {'F1 Weighted':<12}")
    print("-" * 65)
    print(
        f"{'baseline':<20} {metrics['accuracy']:<10.4f} {metrics['f1_macro']:<10.4f} {metrics['f1_weighted']:<12.4f}"
    )
    print("=" * 65 + "\n")

    return metrics


if __name__ == "__main__":
    run()
