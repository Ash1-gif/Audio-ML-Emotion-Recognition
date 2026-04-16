"""
tests/test_models.py — Unit tests for classifier architectures.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.models.classifier import (
    MLPClassifier,
    CNNClassifier,
    TransformerClassifier,
    HybridClassifier,
    SKLearnWrapper,
)
from src.models.train import EarlyStopping, make_dataloader

BATCH = 8
N_CLASSES = 8
ACOUSTIC_DIM = 200
EMBEDDING_DIM = 64  # Small for tests
SEQ_LEN = 20


# ─────────────── MLPClassifier ───────────────

class TestMLPClassifier:
    @pytest.fixture
    def model(self):
        return MLPClassifier(
            input_dim=ACOUSTIC_DIM, n_classes=N_CLASSES,
            hidden_dims=[64, 32], dropout=0.1, batch_norm=True
        )

    def test_forward_shape(self, model):
        x = torch.randn(BATCH, ACOUSTIC_DIM)
        out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_single_sample(self, model):
        model.eval()
        x = torch.randn(1, ACOUSTIC_DIM)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, N_CLASSES)

    def test_no_nan_output(self, model):
        model.eval()
        x = torch.randn(BATCH, ACOUSTIC_DIM)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()

    def test_gradient_flows(self, model):
        x = torch.randn(BATCH, ACOUSTIC_DIM)
        y = torch.randint(0, N_CLASSES, (BATCH,))
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                assert not torch.isnan(p.grad).any()


# ─────────────── CNNClassifier ───────────────

class TestCNNClassifier:
    @pytest.fixture
    def model(self):
        return CNNClassifier(
            input_channels=13, n_classes=N_CLASSES,
            conv_channels=[16, 32], fc_dims=[64], dropout=0.1
        )

    def test_forward_shape(self, model):
        # (batch, channels, time)
        x = torch.randn(BATCH, 13, 100)
        out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_variable_time_length(self, model):
        """CNN should work with any time length via adaptive pooling."""
        model.eval()
        for T in (50, 100, 200):
            x = torch.randn(BATCH, 13, T)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (BATCH, N_CLASSES)


# ─────────────── TransformerClassifier ───────────────

class TestTransformerClassifier:
    @pytest.fixture
    def model(self):
        return TransformerClassifier(
            input_dim=EMBEDDING_DIM, n_classes=N_CLASSES,
            d_model=32, n_heads=4, n_layers=2, ffn_dim=64,
            dropout=0.1, max_seq_len=100
        )

    def test_forward_shape(self, model):
        x = torch.randn(BATCH, SEQ_LEN, EMBEDDING_DIM)
        out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_single_token(self, model):
        model.eval()
        x = torch.randn(BATCH, 1, EMBEDDING_DIM)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_no_nan_with_padding_mask(self, model):
        model.eval()
        x = torch.randn(BATCH, SEQ_LEN, EMBEDDING_DIM)
        # Mask: last 5 tokens are padding (True = ignore)
        mask = torch.zeros(BATCH, SEQ_LEN + 1, dtype=torch.bool)
        mask[:, -5:] = True
        with torch.no_grad():
            out = model(x, src_key_padding_mask=mask)
        assert not torch.isnan(out).any()


# ─────────────── HybridClassifier ───────────────

class TestHybridClassifier:
    @pytest.mark.parametrize("fusion", ["concatenation", "gating", "attention"])
    def test_all_fusion_strategies(self, fusion):
        model = HybridClassifier(
            acoustic_dim=ACOUSTIC_DIM, embedding_dim=EMBEDDING_DIM,
            n_classes=N_CLASSES, hidden_dims=[64], dropout=0.1,
            fusion_strategy=fusion,
        )
        model.eval()
        a = torch.randn(BATCH, ACOUSTIC_DIM)
        e = torch.randn(BATCH, EMBEDDING_DIM)
        with torch.no_grad():
            out = model(a, e)
        assert out.shape == (BATCH, N_CLASSES), f"Failed for fusion={fusion}"

    def test_gradient_hybrid(self):
        model = HybridClassifier(
            acoustic_dim=ACOUSTIC_DIM, embedding_dim=EMBEDDING_DIM,
            n_classes=N_CLASSES, hidden_dims=[64], dropout=0.0,
            fusion_strategy="concatenation",
        )
        a = torch.randn(BATCH, ACOUSTIC_DIM)
        e = torch.randn(BATCH, EMBEDDING_DIM)
        y = torch.randint(0, N_CLASSES, (BATCH,))
        logits = model(a, e)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        # All parameters with requires_grad should have gradients
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"


# ─────────────── SKLearnWrapper ───────────────

class TestSKLearnWrapper:
    def test_fit_predict(self, tmp_path):
        from sklearn.svm import SVC
        X = np.random.randn(50, 20).astype(np.float32)
        y = np.random.randint(0, 4, 50)
        clf = SKLearnWrapper(SVC(probability=True))
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (50,)
        proba = clf.predict_proba(X)
        assert proba.shape == (50, 4)

    def test_save_load(self, tmp_path):
        from sklearn.svm import SVC
        X = np.random.randn(20, 10).astype(np.float32)
        y = np.random.randint(0, 2, 20)
        clf = SKLearnWrapper(SVC())
        clf.fit(X, y)
        save_path = str(tmp_path / "model.joblib")
        clf.save(save_path)
        loaded = SKLearnWrapper.load(save_path)
        np.testing.assert_array_equal(clf.predict(X), loaded.predict(X))


# ─────────────── EarlyStopping ───────────────

class TestEarlyStopping:
    def test_stops_after_patience(self):
        es = EarlyStopping(patience=3, min_delta=0.01, mode="max")
        values = [0.5, 0.5, 0.5, 0.5]  # No improvement
        stops = [es(v) for v in values]
        assert stops[-1] is True  # Should have stopped

    def test_resets_on_improvement(self):
        es = EarlyStopping(patience=3, min_delta=0.0, mode="max")
        assert not es(0.5)
        assert not es(0.4)  # Worse
        assert not es(0.6)  # Better — resets counter
        assert not es(0.5)  # Worse again (counter = 1, not 3)

    def test_mode_min(self):
        es = EarlyStopping(patience=2, min_delta=0.0, mode="min")
        assert not es(1.0)
        assert not es(0.9)  # Better (lower)
        es2 = EarlyStopping(patience=2, min_delta=0.0, mode="min")
        assert not es2(1.0)
        assert not es2(1.0)  # No improvement
        assert es2(1.0)      # Should stop


# ─────────────── DataLoader helpers ───────────────

class TestMakeDataloader:
    def test_basic_dataloader(self):
        X = np.random.randn(100, ACOUSTIC_DIM).astype(np.float32)
        y = np.random.randint(0, N_CLASSES, 100).astype(np.int64)
        loader = make_dataloader(X, y, batch_size=16, shuffle=False)
        batch_X, batch_y = next(iter(loader))
        assert batch_X.shape == (16, ACOUSTIC_DIM)
        assert batch_y.shape == (16,)

    def test_weighted_sampler(self):
        X = np.random.randn(200, 10).astype(np.float32)
        y = np.array([0] * 180 + [1] * 20, dtype=np.int64)
        weights = np.array([1.0, 9.0])  # Upsample minority
        loader = make_dataloader(X, y, batch_size=32, class_weights=weights)
        # Should iterate without error
        batches = list(loader)
        assert len(batches) > 0