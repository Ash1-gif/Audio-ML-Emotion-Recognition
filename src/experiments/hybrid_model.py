"""
Hybrid model experiment — fuses acoustic features + SSL embeddings.

This is the flagship experiment. Key design choices:
  - Acoustic branch: 40 MFCCs + deltas + pitch + spectral → ~600-dim vector
  - Embedding branch: wav2vec2 mean-pooled layer → 768-dim vector
  - Fusion: configurable (concatenation / attention / gating)
  - Classifier: Transformer or MLP head on fused representation
  - Training: AdamW + cosine LR + early stopping + AMP
"""

import logging
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.loader import load_all_datasets, train_val_test_split
from src.data.preprocessing import preprocess, AudioAugmentor
from src.features.acoustic_features import AcousticFeatureExtractor
from src.features.wav2vec_features import EmbeddingExtractor
from src.models.classifier import HybridClassifier
from src.models.train import Trainer, make_hybrid_dataloader
from src.models.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_training_history,
    evaluate_noise_robustness,
    plot_noise_robustness,
    print_metrics,
)
from src.utils.config import get_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def run(config_path: str = "configs/config.yaml") -> dict:
    """
    Run the full hybrid model experiment.

    Returns:
        Dict of test-set evaluation metrics.
    """
    config = get_config(config_path)
    setup_logging(config.logging.level, config.logging.log_dir)
    logger.info("=== Hybrid Model Experiment (Acoustic + wav2vec2) ===")

    # ── 1. Load & split data ──
    df = load_all_datasets(
        ravdess_dir=Path(config.data.raw_dir),
        cremad_dir=Path(config.data.raw_dir),
        metadata_cache=config.data.metadata_path,
    )
    train_df, val_df, test_df = train_val_test_split(df, speaker_independent=True)

    # ── 2. Preprocess audio ──
    sr = config.audio.sample_rate
    max_dur = config.audio.max_duration
    augmentor = AudioAugmentor(p=0.3)  # Light augmentation for train only

    def _load(subset_df, augment: bool = False):
        waves, labels = [], []
        aug = augmentor if augment else None
        for _, row in subset_df.iterrows():
            w = preprocess(
                row["path"], target_sr=sr, max_duration=max_dur, augmentor=aug
            )
            if w is not None:
                waves.append(w)
                labels.append(row["emotion_id"])
        return waves, np.array(labels, dtype=np.int64)

    logger.info("Loading waveforms...")
    X_train_raw, y_train = _load(train_df, augment=True)
    X_val_raw, y_val = _load(val_df, augment=False)
    X_test_raw, y_test = _load(test_df, augment=False)

    # ── 3. Extract acoustic features ──
    acfg = config.acoustic_features
    acoustic_extractor = AcousticFeatureExtractor(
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
    A_train = np.array([acoustic_extractor(w) for w in X_train_raw], dtype=np.float32)
    A_val = np.array([acoustic_extractor(w) for w in X_val_raw], dtype=np.float32)
    A_test = np.array([acoustic_extractor(w) for w in X_test_raw], dtype=np.float32)

    # Normalize acoustic features
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    A_train = scaler.fit_transform(A_train)
    A_val = scaler.transform(A_val)
    A_test = scaler.transform(A_test)

    logger.info(f"Acoustic features: {A_train.shape}")

    # ── 4. Extract SSL embeddings ──
    emb_cfg = config.wav2vec2
    emb_extractor = EmbeddingExtractor(
        model_name=emb_cfg.model_name,
        model_type="wav2vec2",
        layer_index=emb_cfg.layer_index,
        pooling_strategy=emb_cfg.pooling_strategy,
        batch_size=emb_cfg.batch_size,
    )

    logger.info("Extracting wav2vec2 embeddings...")
    E_train = emb_extractor(X_train_raw)
    E_val = emb_extractor(X_val_raw)
    E_test = emb_extractor(X_test_raw)
    emb_extractor.unload()
    logger.info(f"Embeddings: {E_train.shape}")

    # ── 5. Build model ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = len(config.data.label_map)
    hybrid_cfg = config.experiments.hybrid

    model = HybridClassifier(
        acoustic_dim=A_train.shape[1],
        embedding_dim=E_train.shape[1],
        n_classes=n_classes,
        hidden_dims=list(config.models.mlp_classifier.hidden_dims),
        dropout=config.models.mlp_classifier.dropout,
        fusion_strategy=hybrid_cfg.fusion_strategy,
    )
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"HybridClassifier: {total_params:,} parameters | fusion={hybrid_cfg.fusion_strategy}"
    )

    # ── 6. Train ──
    train_loader = make_hybrid_dataloader(
        A_train, E_train, y_train, batch_size=config.training.batch_size
    )
    val_loader = make_hybrid_dataloader(
        A_val, E_val, y_val, batch_size=config.training.batch_size, shuffle=False
    )

    trainer = Trainer(
        model,
        config,
        device,
        output_dir=f"{config.outputs.models_dir}/hybrid_checkpoints",
    )
    history = trainer.fit(train_loader, val_loader, hybrid=True)
    trainer.load_checkpoint("best_model.pt")

    # ── 7. Evaluate on test set ──
    model.eval()
    all_preds, all_proba = [], []
    test_loader = make_hybrid_dataloader(
        A_test, E_test, y_test, batch_size=config.training.batch_size, shuffle=False
    )
    with torch.no_grad():
        for X_a, X_e, _ in test_loader:
            logits = model(X_a.to(device), X_e.to(device))
            proba = F.softmax(logits, dim=-1).cpu().numpy()
            all_proba.append(proba)
            all_preds.extend(logits.argmax(1).cpu().numpy())

    y_proba = np.vstack(all_proba)
    y_pred = np.array(all_preds)
    class_names = config.data.class_names
    metrics = compute_metrics(y_test, y_pred, y_proba, class_names)
    print_metrics(metrics, title="Hybrid Model Test Metrics")

    # ── 8. Plots ──
    out_plots = config.outputs.plots_dir
    plot_confusion_matrix(
        y_test,
        y_pred,
        class_names,
        output_path=f"{out_plots}/hybrid_cm.png",
        title="Hybrid Model Confusion Matrix",
    )
    plot_training_history(history, output_path=f"{out_plots}/hybrid_history.png")

    # ── 9. Noise robustness ──
    if config.evaluation.noise_robustness.enabled:
        logger.info("Running noise robustness evaluation...")

        # Prepare a predict_fn that fuses both inputs
        def predict_fn(mdl, waves):
            acfeats = np.array([acoustic_extractor(w) for w in waves], dtype=np.float32)
            acfeats = scaler.transform(acfeats)
            emb_extractor_tmp = EmbeddingExtractor(
                model_name=emb_cfg.model_name,
                model_type="wav2vec2",
                layer_index=emb_cfg.layer_index,
            )
            embs = emb_extractor_tmp(waves)
            emb_extractor_tmp.unload()
            mdl.eval()
            with torch.no_grad():
                logits = mdl(
                    torch.from_numpy(acfeats).to(device),
                    torch.from_numpy(embs).to(device),
                )
            return logits.argmax(1).cpu().numpy()

        noise_df = evaluate_noise_robustness(
            model,
            predict_fn,
            X_test_raw[:200],
            y_test[:200],  # Subset for speed
            snr_levels=list(config.evaluation.noise_robustness.snr_levels),
            output_path=f"{config.outputs.results_dir}/noise_robustness.csv",
        )
        plot_noise_robustness(noise_df, output_path=f"{out_plots}/noise_robustness.png")

    # ── 10. Save metrics ──
    results_path = Path(config.outputs.results_dir) / "hybrid_metrics.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, float)}
    with open(results_path, "w") as f:
        json.dump(scalar_metrics, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    return metrics


if __name__ == "__main__":
    run()
