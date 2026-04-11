"""
Training pipeline for PyTorch emotion classifiers.

Supports:
  - Mixed-precision training (AMP)
  - Cosine LR annealing with warm-up
  - Early stopping
  - MLflow / W&B experiment tracking
  - Gradient clipping
  - Label smoothing

Usage:
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader)
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

logger = logging.getLogger(__name__)


# ─────────────── Dataset helpers ───────────────

def make_dataloader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    class_weights: Optional[np.ndarray] = None,
    num_workers: int = 0,
) -> DataLoader:
    """
    Build a DataLoader from numpy arrays.

    Args:
        features: (N, D) float32 feature matrix.
        labels: (N,) int64 label array.
        batch_size: Samples per batch.
        shuffle: Shuffle order each epoch.
        class_weights: Per-class weights for balanced sampling.
        num_workers: DataLoader worker count.

    Returns:
        Configured DataLoader.
    """
    X = torch.from_numpy(features).float()
    y = torch.from_numpy(labels).long()
    dataset = TensorDataset(X, y)

    sampler = None
    if class_weights is not None and shuffle:
        sample_weights = torch.tensor(class_weights)[y]
        sampler = WeightedRandomSampler(sample_weights, len(dataset))
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_hybrid_dataloader(
    acoustic: np.ndarray,
    embeddings: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
) -> DataLoader:
    """DataLoader for the hybrid model (two feature inputs)."""
    X_a = torch.from_numpy(acoustic).float()
    X_e = torch.from_numpy(embeddings).float()
    y = torch.from_numpy(labels).long()
    dataset = TensorDataset(X_a, X_e, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ─────────────── Trainer ───────────────

class Trainer:
    """
    General-purpose trainer for PyTorch emotion classifiers.

    Args:
        model: PyTorch module to train.
        config: ConfigDict with training parameters.
        device: Torch device.
        output_dir: Where to save checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        config,
        device: torch.device,
        output_dir: str = "models/checkpoints",
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        tr = config.training
        self.optimizer = self._build_optimizer(tr)
        self.scheduler = self._build_scheduler(tr)
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=getattr(tr, "label_smoothing", 0.0)
        )
        self.scaler = GradScaler(enabled=getattr(tr, "mixed_precision", False))
        self.grad_clip = getattr(tr, "gradient_clipping", 1.0)
        self.early_stopping = EarlyStopping(
            patience=tr.early_stopping.patience,
            min_delta=tr.early_stopping.min_delta,
            mode="max",  # monitoring F1 (higher is better)
        )

    # ── Optimiser / scheduler ──

    def _build_optimizer(self, tr) -> torch.optim.Optimizer:
        opt_cfg = tr.optimizer
        name = opt_cfg.name.lower()
        if name == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=opt_cfg.lr,
                weight_decay=opt_cfg.weight_decay,
                betas=tuple(opt_cfg.betas),
            )
        elif name == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=opt_cfg.lr)
        elif name == "sgd":
            return torch.optim.SGD(
                self.model.parameters(), lr=opt_cfg.lr, momentum=0.9, weight_decay=opt_cfg.weight_decay
            )
        raise ValueError(f"Unknown optimizer: {name}")

    def _build_scheduler(self, tr) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        if not hasattr(tr, "scheduler"):
            return None
        sch = tr.scheduler
        name = sch.name.lower()
        if name == "cosine_annealing":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=sch.T_max, eta_min=sch.eta_min
            )
        elif name == "step":
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        elif name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=5
            )
        return None

    # ── Training loop ──

    def _train_epoch(
        self, loader: DataLoader, hybrid: bool = False
    ) -> Tuple[float, float]:
        """Run one training epoch. Returns (avg_loss, accuracy)."""
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            self.optimizer.zero_grad(set_to_none=True)

            if hybrid:
                X_a, X_e, y = [t.to(self.device) for t in batch]
                with autocast(enabled=self.scaler.is_enabled()):
                    logits = self.model(X_a, X_e)
            else:
                X, y = [t.to(self.device) for t in batch]
                with autocast(enabled=self.scaler.is_enabled()):
                    logits = self.model(X)

            with autocast(enabled=self.scaler.is_enabled()):
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)

        return total_loss / total, correct / total

    @torch.no_grad()
    def _eval_epoch(
        self, loader: DataLoader, hybrid: bool = False
    ) -> Tuple[float, float, float]:
        """Evaluate one epoch. Returns (avg_loss, accuracy, macro_f1)."""
        from sklearn.metrics import f1_score

        self.model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []

        for batch in loader:
            if hybrid:
                X_a, X_e, y = [t.to(self.device) for t in batch]
                logits = self.model(X_a, X_e)
            else:
                X, y = [t.to(self.device) for t in batch]
                logits = self.model(X)

            loss = self.criterion(logits, y)
            total_loss += loss.item() * len(y)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

        n = len(all_labels)
        acc = sum(p == l for p, l in zip(all_preds, all_labels)) / n
        f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return total_loss / n, acc, f1

    # ── Public API ──

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: Optional[int] = None,
        hybrid: bool = False,
    ) -> Dict[str, List[float]]:
        """
        Train the model for *num_epochs* epochs.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            num_epochs: Override config num_epochs.
            hybrid: If True, expect (acoustic, embedding, label) batches.

        Returns:
            Dict with keys: train_loss, train_acc, val_loss, val_acc, val_f1.
        """
        n_epochs = num_epochs or self.config.training.num_epochs
        history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [], "val_f1": [],
        }
        best_f1 = -1.0

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._train_epoch(train_loader, hybrid=hybrid)
            va_loss, va_acc, va_f1 = self._eval_epoch(val_loader, hybrid=hybrid)

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(va_f1)
                else:
                    self.scheduler.step()

            # Record
            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(va_loss)
            history["val_acc"].append(va_acc)
            history["val_f1"].append(va_f1)

            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch:03d}/{n_epochs}  "
                f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
                f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}  val_f1={va_f1:.4f}  "
                f"lr={lr:.2e}  ({elapsed:.1f}s)"
            )

            # Save best
            if va_f1 > best_f1:
                best_f1 = va_f1
                self.save_checkpoint("best_model.pt")

            # Early stopping
            if self.early_stopping(va_f1):
                logger.info(f"Early stopping at epoch {epoch} (best val_f1={best_f1:.4f})")
                break

        return history

    def save_checkpoint(self, filename: str = "checkpoint.pt") -> None:
        path = self.output_dir / filename
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": dict(self.config),
            },
            path,
        )
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, filename: str = "best_model.pt") -> None:
        path = self.output_dir / filename
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Checkpoint loaded: {path}")


# ─────────────── Early stopping ───────────────

class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = "max") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float("-inf") if mode == "max" else float("inf")

    def __call__(self, value: float) -> bool:
        """Return True if training should stop."""
        improved = (
            value > self.best_value + self.min_delta
            if self.mode == "max"
            else value < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience