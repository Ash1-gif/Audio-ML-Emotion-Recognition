"""
main.py — entry point for all experiments.

Usage:
    python main.py --experiment baseline
    python main.py --experiment wav2vec2
    python main.py --experiment hubert
    python main.py --experiment hybrid
    python main.py --experiment all
"""

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Audio ML Emotion Recognition Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Experiments:
  baseline   — SVM / RandomForest on acoustic features (MFCC, pitch, spectral)
  wav2vec2   — MLP on wav2vec2-base frozen embeddings
  hubert     — MLP on HuBERT-base frozen embeddings
  hybrid     — Best model: acoustic + wav2vec2 embeddings, learned fusion
  all        — Run all experiments in sequence and compare
        """,
    )
    parser.add_argument(
        "--experiment",
        choices=["baseline", "wav2vec2", "hubert", "hybrid", "all"],
        default="hybrid",
        help="Which experiment to run (default: hybrid)",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML config (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="After running, generate a cross-experiment comparison plot",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Ensure output directories exist
    for d in ["outputs/plots", "outputs/results", "outputs/logs",
              "models/saved_models", "models/checkpoints"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    results = {}

    if args.experiment in ("baseline", "all"):
        from src.experiments.baseline import run as run_baseline
        results["baseline"] = run_baseline(args.config)

    if args.experiment in ("wav2vec2", "all"):
        from src.experiments.wav2vec_only import run as run_emb
        results["wav2vec2"] = run_emb(args.config, embedding_model="wav2vec2")

    if args.experiment in ("hubert", "all"):
        from src.experiments.wav2vec_only import run as run_emb
        results["hubert"] = run_emb(args.config, embedding_model="hubert")

    if args.experiment in ("hybrid", "all"):
        from src.experiments.hybrid_model import run as run_hybrid
        results["hybrid"] = run_hybrid(args.config)

    # Optional comparison plot
    if args.compare and len(results) > 1:
        from src.models.evaluate import compare_experiments
        compare_experiments(
            results,
            output_path="outputs/plots/experiment_comparison.png",
        )
        logger.info("Comparison plot saved to outputs/plots/experiment_comparison.png")

    # Summary table
    print("\n" + "=" * 65)
    print(f"{'Experiment':<20} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12}")
    print("-" * 65)
    for name, m in results.items():
        print(
            f"{name:<20} {m['accuracy']:>10.4f} {m['f1_macro']:>10.4f} {m['f1_weighted']:>12.4f}"
        )
    print("=" * 65)


if __name__ == "__main__":
    main()