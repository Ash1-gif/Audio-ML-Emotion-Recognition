"""
SSL speech model embedding extraction.

Supports:
  - wav2vec 2.0  (facebook/wav2vec2-base-960h)
  - HuBERT        (facebook/hubert-base-ls960)
  - WavLM         (microsoft/wavlm-base)

All models share the same EmbeddingExtractor interface.
Extracted embeddings are fixed-length vectors per audio clip, obtained by
pooling the chosen transformer layer's hidden states across time.
"""

import logging
from typing import List, Optional, Union

import numpy as np
import torch
from transformers import (
    Wav2Vec2Model, Wav2Vec2Processor,
    HubertModel, Wav2Vec2FeatureExtractor,
    AutoModel, AutoProcessor,
)

logger = logging.getLogger(__name__)

_SUPPORTED_MODELS = {
    "wav2vec2": {
        "model_cls": Wav2Vec2Model,
        "processor_cls": Wav2Vec2Processor,
        "default_name": "facebook/wav2vec2-base-960h",
    },
    "hubert": {
        "model_cls": HubertModel,
        "processor_cls": Wav2Vec2FeatureExtractor,
        "default_name": "facebook/hubert-base-ls960",
    },
}


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class EmbeddingExtractor:
    """
    Extract fixed-length embeddings from a pre-trained SSL speech model.

    Embeddings come from the hidden states of a chosen transformer layer,
    aggregated across the time dimension using *pooling_strategy*.

    Args:
        model_name: HuggingFace model identifier or local path.
        model_type: One of 'wav2vec2', 'hubert', 'auto'.
        layer_index: Which transformer layer to extract (-1 = last).
        pooling_strategy: 'mean' | 'max' | 'cls' | 'std'.
        device: 'auto' | 'cpu' | 'cuda' | 'mps'.
        batch_size: Number of clips per forward pass.
        sr: Expected input sample rate (16 kHz for all base models).
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base-960h",
        model_type: str = "wav2vec2",
        layer_index: int = -1,
        pooling_strategy: str = "mean",
        device: str = "auto",
        batch_size: int = 16,
        sr: int = 16000,
    ) -> None:
        self.model_name = model_name
        self.model_type = model_type
        self.layer_index = layer_index
        self.pooling_strategy = pooling_strategy
        self.device = _resolve_device(device)
        self.batch_size = batch_size
        self.sr = sr

        self._model: Optional[torch.nn.Module] = None
        self._processor = None

    # ─────────────── Lazy loading ───────────────

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        logger.info(f"Loading {self.model_type} model: {self.model_name}")

        if self.model_type in _SUPPORTED_MODELS:
            cfg = _SUPPORTED_MODELS[self.model_type]
            self._processor = cfg["processor_cls"].from_pretrained(self.model_name)
            self._model = cfg["model_cls"].from_pretrained(
                self.model_name, output_hidden_states=True
            )
        else:
            # Fallback: use Auto classes
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name, output_hidden_states=True
            )

        self._model.eval()
        self._model.to(self.device)
        logger.info(f"Model loaded on {self.device} | embedding_dim={self.embedding_dim}")

    # ─────────────── Properties ───────────────

    @property
    def embedding_dim(self) -> int:
        """Return the model's hidden size (e.g. 768 for *-base models)."""
        self._ensure_loaded()
        # All wav2vec2/hubert base models have 768-dim hidden states
        return self._model.config.hidden_size

    # ─────────────── Core extraction ───────────────

    def _pool(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Pool hidden state tensor from (B, T, D) to (B, D).

        Args:
            hidden: Float tensor of shape (batch, time, dim).

        Returns:
            Pooled tensor of shape (batch, dim).
        """
        if self.pooling_strategy == "mean":
            return hidden.mean(dim=1)
        elif self.pooling_strategy == "max":
            return hidden.max(dim=1).values
        elif self.pooling_strategy == "std":
            return hidden.std(dim=1)
        elif self.pooling_strategy == "mean_std":
            return torch.cat([hidden.mean(dim=1), hidden.std(dim=1)], dim=-1)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

    @torch.no_grad()
    def _forward_batch(self, waveforms: List[np.ndarray]) -> np.ndarray:
        """Run a single forward pass on a batch of waveforms."""
        inputs = self._processor(
            waveforms,
            sampling_rate=self.sr,
            return_tensors="pt",
            padding=True,
        )
        # Move inputs to device
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        outputs = self._model(
            input_values=input_values,
            attention_mask=attention_mask,
        )

        # Select hidden state from chosen layer
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            hidden = outputs.hidden_states[self.layer_index]   # (B, T, D)
        else:
            hidden = outputs.last_hidden_state                  # fallback

        pooled = self._pool(hidden)    # (B, D)
        return pooled.cpu().float().numpy()

    def extract(self, waveforms: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Extract embeddings for one or more waveforms.

        Args:
            waveforms: Single waveform (1-D array) or list of waveforms.
                       All waveforms must be at *self.sr* Hz (float32).

        Returns:
            Embedding matrix of shape (n_samples, embedding_dim).
        """
        self._ensure_loaded()

        if isinstance(waveforms, np.ndarray) and waveforms.ndim == 1:
            waveforms = [waveforms]

        all_embeddings = []
        for i in range(0, len(waveforms), self.batch_size):
            batch = [w.astype(np.float32) for w in waveforms[i : i + self.batch_size]]
            try:
                embs = self._forward_batch(batch)
                all_embeddings.append(embs)
            except Exception as e:
                logger.error(f"Embedding extraction failed on batch {i}: {e}")
                # Return zeros for the failed batch
                dim = self.embedding_dim
                if self.pooling_strategy == "mean_std":
                    dim *= 2
                all_embeddings.append(np.zeros((len(batch), dim), dtype=np.float32))

        return np.vstack(all_embeddings)

    def __call__(self, waveforms: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        return self.extract(waveforms)

    def unload(self) -> None:
        """Free GPU memory."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.info(f"Model {self.model_name} unloaded")


# ─────────────── Layer-wise analysis ───────────────

class LayerWiseExtractor(EmbeddingExtractor):
    """
    Extract embeddings from every transformer layer simultaneously.
    Useful for analysing which layers encode emotion best.

    Returns embeddings of shape (n_samples, n_layers, embedding_dim).
    """

    @torch.no_grad()
    def extract_all_layers(
        self, waveforms: Union[np.ndarray, List[np.ndarray]]
    ) -> np.ndarray:
        """
        Returns:
            Array of shape (n_samples, n_layers, embedding_dim).
        """
        self._ensure_loaded()

        if isinstance(waveforms, np.ndarray) and waveforms.ndim == 1:
            waveforms = [waveforms]

        results = []
        for i in range(0, len(waveforms), self.batch_size):
            batch = [w.astype(np.float32) for w in waveforms[i : i + self.batch_size]]
            inputs = self._processor(
                batch, sampling_rate=self.sr, return_tensors="pt", padding=True
            )
            input_values = inputs.input_values.to(self.device)
            outputs = self._model(input_values=input_values)
            # hidden_states: tuple of (B, T, D) tensors
            layer_embeddings = np.stack(
                [self._pool(h).cpu().float().numpy() for h in outputs.hidden_states],
                axis=1,
            )   # (B, n_layers, D)
            results.append(layer_embeddings)

        return np.vstack(results)