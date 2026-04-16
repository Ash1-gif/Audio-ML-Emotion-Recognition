"""
tests/test_preprocessing.py — Unit tests for audio preprocessing utilities.
"""

import numpy as np
import pytest

# Ensure src is importable when running from project root
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import (
    trim_silence,
    normalize_duration,
    normalize_amplitude,
    add_white_noise,
    add_pink_noise,
    pitch_shift,
    time_stretch,
    random_gain,
    AudioAugmentor,
)

SR = 16000
DURATION = 2  # seconds


@pytest.fixture
def sine_wave():
    """440 Hz sine wave, 2 seconds at 16 kHz."""
    t = np.linspace(0, DURATION, SR * DURATION, endpoint=False)
    return np.sin(2 * np.pi * 440 * t).astype(np.float32)


@pytest.fixture
def silent_padded(sine_wave):
    """Sine with 0.5 s of silence on each end."""
    pad = np.zeros(SR // 2, dtype=np.float32)
    return np.concatenate([pad, sine_wave, pad])


# ─────────────── trim_silence ───────────────

class TestTrimSilence:
    def test_removes_leading_trailing_silence(self, silent_padded, sine_wave):
        trimmed = trim_silence(silent_padded, top_db=20)
        # Should be close to the sine length (within 1 hop)
        assert abs(len(trimmed) - len(sine_wave)) < 1024

    def test_does_not_over_trim(self, sine_wave):
        trimmed = trim_silence(sine_wave, top_db=20)
        assert len(trimmed) > 0

    def test_all_silence_returns_original(self):
        silence = np.zeros(SR, dtype=np.float32)
        result = trim_silence(silence, top_db=20)
        assert len(result) == SR  # Guard kicks in


# ─────────────── normalize_duration ───────────────

class TestNormalizeDuration:
    @pytest.mark.parametrize("strategy", ["pad_right", "pad_center"])
    def test_pads_short_signal(self, strategy):
        short = np.ones(SR, dtype=np.float32)
        target = SR * 3
        result = normalize_duration(short, target, strategy=strategy)
        assert len(result) == target

    @pytest.mark.parametrize("strategy", ["center_crop", "random_crop"])
    def test_crops_long_signal(self, strategy):
        long = np.ones(SR * 5, dtype=np.float32)
        target = SR * 2
        result = normalize_duration(long, target, strategy=strategy)
        assert len(result) == target

    def test_exact_length_unchanged(self):
        signal = np.ones(SR, dtype=np.float32)
        result = normalize_duration(signal, SR)
        assert len(result) == SR

    def test_pad_center_symmetric(self):
        short = np.zeros(100, dtype=np.float32)
        short[50] = 1.0
        result = normalize_duration(short, 200, strategy="pad_center")
        assert len(result) == 200
        # The impulse should be near the centre
        impulse_idx = np.argmax(result)
        assert 90 <= impulse_idx <= 110


# ─────────────── normalize_amplitude ───────────────

class TestNormalizeAmplitude:
    def test_normalizes_to_target_rms(self, sine_wave):
        target_db = -23.0
        normalized = normalize_amplitude(sine_wave, target_db=target_db)
        rms_db = 20 * np.log10(np.sqrt(np.mean(normalized ** 2)) + 1e-10)
        assert abs(rms_db - target_db) < 0.5

    def test_silent_signal_unchanged(self):
        silence = np.zeros(SR, dtype=np.float32)
        result = normalize_amplitude(silence)
        assert np.allclose(result, 0.0)


# ─────────────── Noise augmentation ───────────────

class TestNoiseAugmentation:
    def test_white_noise_degrades_snr(self, sine_wave):
        noisy = add_white_noise(sine_wave, snr_db=10)
        assert noisy.shape == sine_wave.shape
        # Noisy signal should differ from original
        assert not np.allclose(noisy, sine_wave)

    def test_white_noise_snr_ordering(self, sine_wave):
        """Higher SNR → less noise → closer to original."""
        noisy_high = add_white_noise(sine_wave, snr_db=40)
        noisy_low = add_white_noise(sine_wave, snr_db=0)
        diff_high = np.mean((noisy_high - sine_wave) ** 2)
        diff_low = np.mean((noisy_low - sine_wave) ** 2)
        assert diff_high < diff_low

    def test_pink_noise_shape(self, sine_wave):
        noisy = add_pink_noise(sine_wave, snr_db=15)
        assert noisy.shape == sine_wave.shape

    def test_pink_noise_has_correct_snr(self, sine_wave):
        """Measured SNR should be within ±3 dB of requested."""
        target_snr = 20.0
        noisy = add_pink_noise(sine_wave, snr_db=target_snr)
        noise = noisy - sine_wave
        signal_power = np.mean(sine_wave ** 2)
        noise_power = np.mean(noise ** 2)
        measured_snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
        assert abs(measured_snr - target_snr) < 3.0


# ─────────────── Pitch / time augmentation ───────────────

class TestPitchTimeAugmentation:
    def test_pitch_shift_preserves_length(self, sine_wave):
        shifted = pitch_shift(sine_wave, SR, n_steps=2)
        assert abs(len(shifted) - len(sine_wave)) < 512

    def test_pitch_shift_changes_signal(self, sine_wave):
        shifted = pitch_shift(sine_wave, SR, n_steps=4)
        assert not np.allclose(shifted[:len(sine_wave)], sine_wave)

    def test_time_stretch_changes_length(self, sine_wave):
        stretched = time_stretch(sine_wave, rate=1.5)
        # Faster → shorter
        assert len(stretched) < len(sine_wave)

    def test_time_stretch_slows_down(self, sine_wave):
        stretched = time_stretch(sine_wave, rate=0.8)
        assert len(stretched) > len(sine_wave)

    def test_random_gain_clips_to_range(self, sine_wave):
        gained = random_gain(sine_wave, min_db=0.0, max_db=0.0)
        assert np.allclose(gained, sine_wave, atol=1e-4)


# ─────────────── AudioAugmentor ───────────────

class TestAudioAugmentor:
    def test_runs_without_error(self, sine_wave):
        aug = AudioAugmentor(p=1.0, use_pitch=False, use_stretch=False)  # skip slow ops
        result = aug(sine_wave, SR)
        assert result is not None
        assert len(result) > 0

    def test_zero_probability_is_identity(self, sine_wave):
        aug = AudioAugmentor(p=0.0)
        result = aug(sine_wave, SR)
        assert np.allclose(result, sine_wave)

    def test_output_dtype(self, sine_wave):
        aug = AudioAugmentor(p=0.5, use_pitch=False, use_stretch=False)
        result = aug(sine_wave, SR)
        # Should still be floating point
        assert result.dtype in (np.float32, np.float64)