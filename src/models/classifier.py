"""
Classifier architectures for speech emotion recognition.

Models:
  - MLPClassifier        : Fully-connected MLP for flattened feature vectors
  - CNNClassifier        : 1-D CNN operating over spectrogram time axis
  - TransformerClassifier: Lightweight transformer encoder + CLS pooling
  - HybridClassifier     : Fuses acoustic + embedding branches (main model)
  - SKLearnWrapper       : Wraps scikit-learn estimators with a common API
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─────────────── Helpers ───────────────

class ResidualBlock(nn.Module):
    """Pre-norm residual block: LayerNorm → Linear → GELU → Dropout → + residual."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


# ─────────────── MLP Classifier ───────────────

class MLPClassifier(nn.Module):
    """
    Fully-connected MLP for fixed-length feature vectors.

    Args:
        input_dim: Dimension of input feature vector.
        n_classes: Number of emotion classes.
        hidden_dims: List of hidden layer sizes.
        dropout: Dropout probability.
        batch_norm: If True, apply BatchNorm1d after each hidden layer.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: List[int] = (512, 256, 128),
        dropout: float = 0.3,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, n_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# ─────────────── CNN Classifier ───────────────

class CNNClassifier(nn.Module):
    """
    1-D CNN operating over the time axis of a (batch, channels, time) input.
    Designed for mel spectrogram or MFCC sequences.

    Input shape: (B, n_mels, T) or (B, n_mfcc, T).
    """

    def __init__(
        self,
        input_channels: int,
        n_classes: int,
        conv_channels: List[int] = (32, 64, 128),
        kernel_size: int = 3,
        pool_size: int = 2,
        fc_dims: List[int] = (256, 128),
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        conv_layers = []
        in_ch = input_channels
        for out_ch in conv_channels:
            conv_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout / 2),
            ]
            in_ch = out_ch
        self.conv = nn.Sequential(*conv_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

        fc_layers = []
        prev = conv_channels[-1]
        for fc_dim in fc_dims:
            fc_layers += [nn.Linear(prev, fc_dim), nn.GELU(), nn.Dropout(dropout)]
            prev = fc_dim
        self.fc = nn.Sequential(*fc_layers)
        self.head = nn.Linear(prev, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)   # (B, conv_channels[-1])
        return self.head(self.fc(x))


# ─────────────── Transformer Classifier ───────────────

class TransformerClassifier(nn.Module):
    """
    Lightweight transformer encoder with sinusoidal positional encoding.
    Uses a learned [CLS] token for classification.

    Input: sequence of frames — shape (B, T, D).
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # Sinusoidal positional encoding
        self.register_buffer(
            "pos_enc", self._make_sinusoidal(max_seq_len + 1, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    @staticmethod
    def _make_sinusoidal(length: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(length, d_model)
        pos = torch.arange(length).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)   # (1, length, d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, input_dim)
            src_key_padding_mask: (B, T+1) optional padding mask.
        """
        B, T, _ = x.shape
        x = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)                         # (B, T+1, d_model)
        x = x + self.pos_enc[:, : T + 1]
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        cls_out = self.norm(x[:, 0])                           # CLS token
        return self.head(cls_out)


# ─────────────── Hybrid Classifier ───────────────

class HybridClassifier(nn.Module):
    """
    Fuses acoustic features and SSL embeddings via configurable strategy.

    Fusion strategies:
      - 'concatenation' : simple concat, then MLP
      - 'attention'     : cross-attention between modalities
      - 'gating'        : learned sigmoid gate per modality
    """

    def __init__(
        self,
        acoustic_dim: int,
        embedding_dim: int,
        n_classes: int,
        hidden_dims: List[int] = (512, 256),
        dropout: float = 0.3,
        fusion_strategy: str = "concatenation",
    ) -> None:
        super().__init__()
        self.fusion_strategy = fusion_strategy

        # Independent projections (normalise scale before fusion)
        self.acoustic_proj = nn.Sequential(
            nn.LayerNorm(acoustic_dim),
            nn.Linear(acoustic_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if fusion_strategy == "gating":
            self.gate_a = nn.Linear(256, 256)
            self.gate_e = nn.Linear(256, 256)
            fused_dim = 256
        elif fusion_strategy == "attention":
            self.cross_attn = nn.MultiheadAttention(256, 4, dropout=dropout, batch_first=True)
            fused_dim = 256 * 2
        else:  # concatenation
            fused_dim = 256 * 2

        # Classification head
        layers = []
        in_d = fused_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            in_d = h
        self.head = nn.Sequential(*layers, nn.Linear(in_d, n_classes))

    def forward(self, acoustic: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        a = self.acoustic_proj(acoustic)    # (B, 256)
        e = self.embedding_proj(embedding)  # (B, 256)

        if self.fusion_strategy == "gating":
            gate = torch.sigmoid(self.gate_a(a) + self.gate_e(e))
            fused = gate * a + (1 - gate) * e
        elif self.fusion_strategy == "attention":
            a_seq = a.unsqueeze(1)  # (B, 1, 256) — treat as single-token sequences
            e_seq = e.unsqueeze(1)
            attended, _ = self.cross_attn(a_seq, e_seq, e_seq)
            fused = torch.cat([attended.squeeze(1), e], dim=-1)
        else:
            fused = torch.cat([a, e], dim=-1)

        return self.head(fused)


# ─────────────── sklearn wrapper ───────────────

class SKLearnWrapper:
    """
    Wraps scikit-learn classifiers with fit/predict/predict_proba interface
    consistent with this project's training pipeline.
    """

    def __init__(self, estimator) -> None:
        self.estimator = estimator

    def fit(self, X: "np.ndarray", y: "np.ndarray") -> "SKLearnWrapper":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: "np.ndarray") -> "np.ndarray":
        return self.estimator.predict(X)

    def predict_proba(self, X: "np.ndarray") -> "np.ndarray":
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X)
        raise NotImplementedError(f"{type(self.estimator)} does not support predict_proba")

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self.estimator, path)
        logger.info(f"SKLearn model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "SKLearnWrapper":
        import joblib
        return cls(joblib.load(path))