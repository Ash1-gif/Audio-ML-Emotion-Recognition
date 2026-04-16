"""
tests/test_features.py — Unit tests for acoustic feature extraction.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.acoustic_features import (
    AcousticFeatureExtractor,
    extract_mfcc,
    extract_pitch,
    extract_spectral_features,
    extract_chroma,
    extract_zcr,
    extract_rms,
    frame_stats,
    batch_extract,
)

SR = 16000


@pytest.fixture
def sine_wave():
    t = np.linspace(0, 2.0, SR * 2, endpoint=False)
    return np.sin(2 * np.pi * 220 * t).astype(np.float32)


@pytest.fixture
def extractor():
    return AcousticFeatureExtractor(
        sr=SR,
        n_mfcc=13,
        include_delta=True,
        include_delta_delta=True,
        include_pitch=True,
        include_spectral=True,
        include_chroma=True,
        include_energy=True,
        include_zcr=True,
    )


# ─────────────── Individual extractors ───────────────

class TestMFCC:
    def test_shape_no_deltas(self, sine_wave):
        mfcc = extract_mfcc(sine_wave, SR, n_mfcc=13,
                            include_delta=False, include_delta_delta=False)
        assert mfcc.shape[0] == 13

    def test_shape_with_deltas(self, sine_wave):
        mfcc = extract_mfcc(sine_wave, SR, n_mfcc=13,
                            include_delta=True, include_delta_delta=True)
        assert mfcc.shape[0] == 39  # 13 * 3

    def test_no_nan(self, sine_wave):
        mfcc = extract_mfcc(sine_wave, SR, n_mfcc=13)
        assert not np.isnan(mfcc).any()

    def test_time_axis_positive(self, sine_wave):
        mfcc = extract_mfcc(sine_wave, SR, n_mfcc=13)
        assert mfcc.shape[1] > 0


class TestPitch:
    def test_returns_tuple(self, sine_wave):
        f0, voiced = extract_pitch(sine_wave, SR)
        assert f0.shape == voiced.shape

    def test_voiced_is_bool(self, sine_wave):
        _, voiced = extract_pitch(sine_wave, SR)
        assert voiced.dtype == bool

    def test_sine_is_mostly_voiced(self, sine_wave):
        _, voiced = extract_pitch(sine_wave, SR, fmin=50, fmax=400)
        # A clean sine should be >50% voiced
        assert voiced.mean() > 0.5

    def test_silence_is_unvoiced(self):
        silence = np.zeros(SR, dtype=np.float32)
        _, voiced = extract_pitch(silence, SR)
        # Should be mostly unvoiced
        assert voiced.mean() < 0.3


class TestSpectralFeatures:
    def test_returns_expected_keys(self, sine_wave):
        feats = extract_spectral_features(sine_wave, SR)
        for key in ("centroid", "bandwidth", "rolloff", "flux", "contrast", "flatness"):
            assert key in feats

    def test_centroid_positive(self, sine_wave):
        feats = extract_spectral_features(sine_wave, SR)
        assert (feats["centroid"] >= 0).all()

    def test_all_no_nan(self, sine_wave):
        feats = extract_spectral_features(sine_wave, SR)
        for k, v in feats.items():
            assert not np.isnan(v).any(), f"NaN in {k}"


class TestChroma:
    def test_shape(self, sine_wave):
        chroma = extract_chroma(sine_wave, SR, n_chroma=12)
        assert chroma.shape[0] == 12

    def test_values_in_range(self, sine_wave):
        chroma = extract_chroma(sine_wave, SR)
        assert chroma.min() >= 0.0


class TestFrameStats:
    def test_output_length(self):
        feat = np.random.randn(13, 100).astype(np.float32)
        stats = frame_stats(feat)
        assert len(stats) == 13 * 5  # 5 stats per feature

    def test_handles_nan(self):
        feat = np.random.randn(5, 50).astype(np.float32)
        feat[2, 10] = np.nan
        stats = frame_stats(feat)
        assert not np.isnan(stats).any()


# ─────────────── AcousticFeatureExtractor ───────────────

class TestAcousticFeatureExtractor:
    def test_extract_returns_1d(self, extractor, sine_wave):
        feat = extractor(sine_wave)
        assert feat.ndim == 1

    def test_consistent_dimension(self, extractor, sine_wave):
        """Two different clips must produce the same feature dimension."""
        f1 = extractor(sine_wave)
        f2 = extractor(sine_wave[:SR])  # half length
        assert len(f1) == len(f2)

    def test_no_nan_or_inf(self, extractor, sine_wave):
        feat = extractor(sine_wave)
        assert not np.isnan(feat).any()
        assert not np.isinf(feat).any()

    def test_dtype_float32(self, extractor, sine_wave):
        feat = extractor(sine_wave)
        assert feat.dtype == np.float32

    def test_feature_dim_property(self, extractor):
        dim = extractor.feature_dim
        assert dim > 0
        # Verify property is consistent with actual extraction
        t = np.zeros(SR, dtype=np.float32)
        assert len(extractor(t)) == dim

    def test_minimal_extractor(self, sine_wave):
        """Extractor with all optional features disabled still works."""
        ext = AcousticFeatureExtractor(
            sr=SR, n_mfcc=13,
            include_delta=False, include_delta_delta=False,
            include_pitch=False, include_spectral=False,
            include_chroma=False, include_energy=False, include_zcr=False,
        )
        feat = ext(sine_wave)
        assert feat.ndim == 1
        assert len(feat) > 0


# ─────────────── Batch extraction ───────────────

class TestBatchExtract:
    def test_output_shape(self, sine_wave):
        waves = [sine_wave, sine_wave[:SR], sine_wave]
        features = batch_extract(waves, sr=SR, n_jobs=1, n_mfcc=13,
                                 include_pitch=False)
        assert features.shape == (3, features.shape[1])

    def test_handles_failed_extraction(self):
        """Empty/broken waveform should produce a zero vector, not raise."""
        waves = [np.zeros(100, dtype=np.float32)]
        features = batch_extract(waves, sr=SR, n_jobs=1, n_mfcc=13,
                                 include_pitch=False, include_spectral=False,
                                 include_chroma=False)
        assert features.shape[0] == 1
        assert not np.isnan(features).any()