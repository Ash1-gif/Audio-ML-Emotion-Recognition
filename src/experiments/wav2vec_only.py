"""
wav2vec2 / HuBERT embeddings-only experiment.

Pipeline:
  1. Load metadata → split
  2. Preprocess audio
  3. Extract SSL embeddings (wav2vec2 or HuBERT)
  4. Train MLP classifier on top of frozen embeddings
  5. Evaluate and log
"""

import logging
from pathlib import Path

import numpy as np
import torch

from src.data.loader import load_all_datasets, train_val_test_split
from src.data.preprocessing import preprocess
from src.features.wav2vec_features import EmbeddingExtractor
from src.models.classifier import MLPClassifier
from src.models.train import Trainer, make_dataloader
from src.models.evaluate import compute_metrics, plot_confusion_matrix, plot_training_history, print_metrics
from src.utils.config import get_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def run(
    config_path: str = "configs/config.yaml",
    embedding_model: str = "wav2vec2",
) -> dict:
    """
    Run the SSL-embeddings-only experiment.

    Args:
        config_path: Path to the YAML config.
        embedding_model: 'wav2vec2' or 'hubert'.

    Returns:
        Dict of test-set evaluation metrics.
    """
    config = get_config(config_path)
    setup_logging(config.logging.level, config.logging.log_dir)
    logger.info(f"=== Embedding-Only Experiment ({embedding_model}) ===")

    # ── 1. Load data ──
    df = load_all_datasets(
        ravdess_dir=Path(config.data.raw_dir) / "RAVDESS",
        cremad_dir=Path(config.data.raw_dir) / "CREMA-D",
        metadata_cache=config.data.metadata_path,
    )
    train_df, val_df, test_df = train_val_test_split(df, speaker_independent=True)

    # ── 2. Preprocess ──
    sr = config.audio.sample_rate
    max_dur = config.audio.max_duration

    def _load(subset_df):
        waves, labels = [], []
        for _, row in subset_df.iterrows():
            w = preprocess(row["path"], target_sr=sr, max_duration=max_dur)
            if w is not None:
                waves.append(w)
                labels.append(row["emotion_id"])
        return waves, np.array(labels, dtype=np.int64)

    logger.info("Loading waveforms...")
    X_train_raw, y_train = _load(train_df)
    X_val_raw, y_val = _load(val_df)
    X_test_raw, y_test = _load(test_df)

    # ── 3. Extract embeddings ──
    emb_cfg = getattr(config, embedding_model)
    extractor = EmbeddingExtractor(
        model_name=emb_cfg.model_name,
        model_type=embedding_model,
        layer_index=emb_cfg.layer_index,
        pooling_strategy=emb_cfg.pooling_strategy,
        batch_size=emb_cfg.batch_size,
    )

    logger.info(f"Extracting {embedding_model} embeddings...")
    X_train = extractor(X_train_raw)
    X_val = extractor(X_val_raw)
    X_test = extractor(X_test_raw)
    extractor.unload()
    logger.info(f"Embedding shape: {X_train.shape}")

    # ── 4. Build dataloaders & model ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = len(config.data.label_map)
    mlp_cfg = config.models.mlp_classifier

    model = MLPClassifier(
        input_dim=X_train.shape[1],
        n_classes=n_classes,
        hidden_dims=list(mlp_cfg.hidden_dims),
        dropout=mlp_cfg.dropout,
        batch_norm=mlp_cfg.batch_norm,
    )
    logger.info(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    train_loader = make_dataloader(X_train, y_train, batch_size=config.training.batch_size)
    val_loader = make_dataloader(X_val, y_val, batch_size=config.training.batch_size, shuffle=False)

    trainer = Trainer(
        model, config, device,
        output_dir=f"{config.outputs.models_dir}/{embedding_model}_checkpoints",
    )

    # ── 5. Train ──
    history = trainer.fit(train_loader, val_loader)
    trainer.load_checkpoint("best_model.pt")

    # ── 6. Evaluate on test set ──
    import torch.nn.functional as F
    model.eval()
    all_preds, all_proba = [], []
    test_loader = make_dataloader(X_test, y_test, batch_size=config.training.batch_size, shuffle=False)
    with torch.no_grad():
        for X_batch, _ in test_loader:
            logits = model(X_batch.to(device))
            proba = F.softmax(logits, dim=-1).cpu().numpy()
            all_proba.append(proba)
            all_preds.extend(logits.argmax(1).cpu().numpy())

    y_proba = np.vstack(all_proba)
    y_pred = np.array(all_preds)
    class_names = config.data.class_names
    metrics = compute_metrics(y_test, y_pred, y_proba, class_names)
    print_metrics(metrics, title=f"{embedding_model.upper()} Test Metrics")

    # ── Plots ──
    plot_confusion_matrix(
        y_test, y_pred, class_names,
        output_path=f"{config.outputs.plots_dir}/{embedding_model}_cm.png",
    )
    plot_training_history(
        history,
        output_path=f"{config.outputs.plots_dir}/{embedding_model}_history.png",
    )

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="wav2vec2", choices=["wav2vec2", "hubert"])
    args = parser.parse_args()
    run(embedding_model=args.model)