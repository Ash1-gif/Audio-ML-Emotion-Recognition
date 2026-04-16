"""
Traditional acoustic feature extraction.

Computes a rich feature vector per audio clip including:
  - MFCCs (+ delta + delta-delta)
  - Log-mel spectrogram statistics
  - Pitch (F0) trajectory
  - Spectral descriptors (centroid, bandwidth, rolloff, flux, contrast)
  - Energy / RMS envelope
  - Zero-crossing rate
  - Chroma features
  - Voice Activity Detection (VAD) ratio

All per-frame features are summarised into a fixed-length vector via
mean, std, min, max, and median statistics across time.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import librosa

logger = logging.getLogger(__name__)


# ─────────────── Individual extractors ───────────────


def extract_mfcc(
    waveform: np.ndarray,
    sr: int,
    n_mfcc: int = 40,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
    include_delta: bool = True,
    include_delta_delta: bool = True,
) -> np.ndarray:
    """
    Extract MFCC features (optionally with delta and delta-delta).

    Returns:
        Feature matrix shape: (n_mfcc * multiplier, n_frames)
        where multiplier is 1, 2, or 3 depending on delta flags.
    """
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    coefficients = [mfcc]
    if include_delta:
        coefficients.append(librosa.feature.delta(mfcc))
    if include_delta_delta:
        coefficients.append(librosa.feature.delta(mfcc, order=2))
    return np.vstack(coefficients)


def extract_pitch(
    waveform: np.ndarray,
    sr: int,
    fmin: float = 50.0,
    fmax: float = 400.0,
    hop_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate fundamental frequency (F0) using librosa's pyin algorithm.

    Returns:
        Tuple of (f0 array, voiced_flag array).
        Unvoiced frames have f0=NaN.
    """
    f0, voiced_flag, _ = librosa.pyin(
        waveform, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length
    )
    return f0, voiced_flag


def extract_spectral_features(
    waveform: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> Dict[str, np.ndarray]:
    """
    Compute a set of spectral descriptors per frame.

    Returns:
        Dict of {feature_name: (1, n_frames) array}.
    """
    stft = np.abs(librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length))
    return {
        "centroid": librosa.feature.spectral_centroid(S=stft, sr=sr, n_fft=n_fft),
        "bandwidth": librosa.feature.spectral_bandwidth(S=stft, sr=sr, n_fft=n_fft),
        "rolloff": librosa.feature.spectral_rolloff(S=stft, sr=sr, n_fft=n_fft),
        "flux": np.diff(stft, axis=1, prepend=stft[:, :1]).sum(axis=0, keepdims=True),
        "contrast": librosa.feature.spectral_contrast(S=stft, sr=sr, n_fft=n_fft),
        "flatness": librosa.feature.spectral_flatness(S=stft),
    }


def extract_chroma(
    waveform: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_chroma: int = 12,
) -> np.ndarray:
    """Return chromagram of shape (n_chroma, n_frames)."""
    return librosa.feature.chroma_stft(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length, n_chroma=n_chroma
    )


def extract_zcr(waveform: np.ndarray, hop_length: int = 512) -> np.ndarray:
    """Return zero-crossing rate of shape (1, n_frames)."""
    return librosa.feature.zero_crossing_rate(waveform, hop_length=hop_length)


def extract_rms(
    waveform: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """Return RMS energy of shape (1, n_frames)."""
    return librosa.feature.rms(y=waveform, frame_length=n_fft, hop_length=hop_length)


# ─────────────── Statistics aggregation ───────────────

_STATS = {
    "mean": np.nanmean,
    "std": np.nanstd,
    "min": np.nanmin,
    "max": np.nanmax,
    "median": np.nanmedian,
}


def frame_stats(feature_matrix: np.ndarray) -> np.ndarray:
    """
    Aggregate a (features, n_frames) matrix into a 1-D summary vector.
    Order: [mean, std, min, max, median] for each feature row.

    Returns:
        1-D array of shape (n_features * 5,)
    """
    stats = [fn(feature_matrix, axis=1) for fn in _STATS.values()]
    return np.concatenate(stats)


# ─────────────── Full pipeline ───────────────


class AcousticFeatureExtractor:
    """
    Stateless extractor that computes a fixed-length acoustic feature vector.

    Usage:
        extractor = AcousticFeatureExtractor(sr=16000, n_mfcc=40)
        feature_vec = extractor(waveform)       # shape: (feature_dim,)
        feature_name = extractor.feature_names  # list of names
    """

    def __init__(
        self,
        sr: int = 16000,
        n_mfcc: int = 40,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: int = 512,
        include_delta: bool = True,
        include_delta_delta: bool = True,
        include_pitch: bool = True,
        include_spectral: bool = True,
        include_chroma: bool = True,
        include_energy: bool = True,
        include_zcr: bool = True,
    ) -> None:
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.include_delta = include_delta
        self.include_delta_delta = include_delta_delta
        self.include_pitch = include_pitch
        self.include_spectral = include_spectral
        self.include_chroma = include_chroma
        self.include_energy = include_energy
        self.include_zcr = include_zcr

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        return self.extract(waveform)

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """
        Extract all enabled features and return a fixed-length vector.

        Args:
            waveform: 1-D float32 audio signal at self.sr Hz.

        Returns:
            1-D feature vector of shape (self.feature_dim,).
        """
        parts = []

        # MFCCs
        mfcc = extract_mfcc(
            waveform,
            self.sr,
            self.n_mfcc,
            self.n_fft,
            self.hop_length,
            include_delta=self.include_delta,
            include_delta_delta=self.include_delta_delta,
        )
        parts.append(frame_stats(mfcc))

        # Pitch
        if self.include_pitch:
            f0, voiced = extract_pitch(waveform, self.sr, hop_length=self.hop_length)
            f0_clean = np.where(voiced, f0, np.nan)
            voiced_ratio = np.array([voiced.mean()])
            pitch_stats = np.array(
                [
                    np.nanmean(f0_clean),
                    np.nanstd(f0_clean),
                    np.nanmin(f0_clean) if voiced.any() else 0.0,
                    np.nanmax(f0_clean) if voiced.any() else 0.0,
                    np.nanmedian(f0_clean),
                ]
            )
            parts.extend([np.nan_to_num(pitch_stats), voiced_ratio])

        # Spectral features
        if self.include_spectral:
            spec = extract_spectral_features(
                waveform, self.sr, self.n_fft, self.hop_length
            )
            for feat_arr in spec.values():
                parts.append(frame_stats(feat_arr))

        # Chroma
        if self.include_chroma:
            chroma = extract_chroma(waveform, self.sr, self.n_fft, self.hop_length)
            parts.append(frame_stats(chroma))

        # Energy / RMS
        if self.include_energy:
            rms = extract_rms(waveform, self.n_fft, self.hop_length)
            parts.append(frame_stats(rms))

        # Zero-crossing rate
        if self.include_zcr:
            zcr = extract_zcr(waveform, self.hop_length)
            parts.append(frame_stats(zcr))

        return np.concatenate(parts).astype(np.float32)

    @property
    def feature_dim(self) -> int:
        """Return the feature vector length (requires a dummy computation)."""
        dummy = np.zeros(self.sr, dtype=np.float32)
        return len(self.extract(dummy))


def batch_extract(
    file_paths: list,
    sr: int = 16000,
    n_jobs: int = 2,
    **extractor_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    from pathlib import Path

    """
    Extract acoustic features for a list of audio file paths.

    Returns:
        Tuple of (features matrix, labels array)
    """
    import librosa
    from joblib import Parallel, delayed

    extractor = AcousticFeatureExtractor(sr=sr, **extractor_kwargs)

    def _extract(file_path):
        try:
            # Load audio file first
            w, _ = librosa.load(file_path, sr=sr, mono=True)
            feat = extractor(w)

            # Extract label from filename CREMA-D format
            fname = Path(file_path).stem
            emotion_code = fname.split("_")[2]
            label_map = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5}
            label = label_map.get(emotion_code, -1)

            return feat, label
        except Exception as e:
            logger.warning(f"Feature extraction failed for {file_path}: {e}")
            return np.zeros(extractor.feature_dim, dtype=np.float32), -1

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_extract)(f) for f in file_paths
    )

    features = np.array([r[0] for r in results], dtype=np.float32)
    labels = np.array([r[1] for r in results], dtype=np.int32)

    # Filter out failed samples
    valid = labels >= 0
    return features[valid], labels[valid]
