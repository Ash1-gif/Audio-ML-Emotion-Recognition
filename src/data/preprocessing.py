"""
Audio preprocessing pipeline.

Handles:
  - Loading and resampling audio to target sample rate
  - Silence trimming (top & tail)
  - Duration normalization (truncate / zero-pad)
  - Noise augmentation (white noise, pitch shift, time stretch, room reverb)
  - Batch preprocessing with multiprocessing support
"""

import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import librosa

logger = logging.getLogger(__name__)


# ─────────────── Core loading ───────────────

def load_audio(
    path: str,
    target_sr: int = 16000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and resample to *target_sr*.

    Args:
        path: Path to audio file (WAV, FLAC, MP3, etc.)
        target_sr: Desired sample rate in Hz.
        mono: If True, convert stereo to mono by averaging channels.

    Returns:
        Tuple of (waveform array, sample_rate).
        Waveform shape: (n_samples,) for mono.
    """
    try:
        waveform, sr = librosa.load(path, sr=target_sr, mono=mono)
        return waveform, sr
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        raise


def trim_silence(
    waveform: np.ndarray,
    top_db: float = 20.0,
    frame_length: int = 512,
    hop_length: int = 128,
) -> np.ndarray:
    """
    Remove leading and trailing silence using energy thresholding.

    Args:
        waveform: 1-D audio signal.
        top_db: Silence threshold relative to peak (dB).
        frame_length: FFT frame length for energy computation.
        hop_length: Hop size in samples.

    Returns:
        Trimmed waveform. Returns original if all energy is below threshold.
    """
    trimmed, _ = librosa.effects.trim(
        waveform, top_db=top_db, frame_length=frame_length, hop_length=hop_length
    )
    if len(trimmed) < 100:          # Guard against over-trimming
        logger.debug("Over-trim detected — returning original waveform")
        return waveform
    return trimmed


def normalize_duration(
    waveform: np.ndarray,
    target_length: int,
    strategy: str = "pad_center",
) -> np.ndarray:
    """
    Truncate or pad waveform to exactly *target_length* samples.

    Args:
        waveform: Input 1-D signal.
        target_length: Desired number of samples.
        strategy: One of:
            - 'pad_right'   : zero-pad at end
            - 'pad_center'  : equal padding on both sides (default)
            - 'random_crop' : random crop when too long
            - 'center_crop' : center crop when too long

    Returns:
        Waveform of shape (target_length,).
    """
    current = len(waveform)

    if current >= target_length:
        # Truncate
        if strategy == "random_crop":
            start = random.randint(0, current - target_length)
        else:
            start = (current - target_length) // 2  # center crop
        return waveform[start : start + target_length]

    # Pad
    deficit = target_length - current
    if strategy == "pad_right":
        return np.pad(waveform, (0, deficit))
    else:  # pad_center
        left = deficit // 2
        right = deficit - left
        return np.pad(waveform, (left, right))


def normalize_amplitude(waveform: np.ndarray, target_db: float = -23.0) -> np.ndarray:
    """
    Loudness normalization to *target_db* dBFS (EBU R128-ish).

    Args:
        waveform: Input 1-D signal.
        target_db: Target RMS level in dBFS.

    Returns:
        Amplitude-normalized waveform.
    """
    rms = np.sqrt(np.mean(waveform ** 2))
    if rms < 1e-10:
        return waveform
    target_rms = 10 ** (target_db / 20.0)
    return waveform * (target_rms / rms)


# ─────────────── Augmentation ───────────────

def add_white_noise(waveform: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add Gaussian white noise at given SNR."""
    signal_power = np.mean(waveform ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = np.random.randn(len(waveform)) * np.sqrt(noise_power)
    return waveform + noise


def add_pink_noise(waveform: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add 1/f (pink) noise at given SNR."""
    n = len(waveform)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1e-10  # Avoid divide-by-zero at DC
    pink_spectrum = 1.0 / np.sqrt(freqs)
    pink_spectrum[0] = 0
    white = np.random.randn(n // 2 + 1) + 1j * np.random.randn(n // 2 + 1)
    pink_fft = white * pink_spectrum
    pink = np.fft.irfft(pink_fft, n=n)
    signal_power = np.mean(waveform ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    pink = pink / (np.sqrt(np.mean(pink ** 2)) + 1e-10) * np.sqrt(noise_power)
    return waveform + pink


def pitch_shift(waveform: np.ndarray, sr: int, n_steps: float = 2.0) -> np.ndarray:
    """Shift pitch by *n_steps* semitones."""
    return librosa.effects.pitch_shift(waveform, sr=sr, n_steps=n_steps)


def time_stretch(waveform: np.ndarray, rate: float = 1.1) -> np.ndarray:
    """Stretch/compress audio by *rate* (>1 = faster, <1 = slower)."""
    return librosa.effects.time_stretch(waveform, rate=rate)


def random_gain(waveform: np.ndarray, min_db: float = -6.0, max_db: float = 6.0) -> np.ndarray:
    """Apply random gain in [min_db, max_db] dB."""
    gain_db = random.uniform(min_db, max_db)
    gain_linear = 10 ** (gain_db / 20.0)
    return np.clip(waveform * gain_linear, -1.0, 1.0)


class AudioAugmentor:
    """
    Composable augmentation pipeline with configurable per-augmentation probability.

    Usage:
        aug = AudioAugmentor(p=0.5)
        augmented = aug(waveform, sr=16000)
    """

    def __init__(
        self,
        p: float = 0.5,
        noise_snr_range: Tuple[float, float] = (5.0, 25.0),
        pitch_range: Tuple[float, float] = (-3.0, 3.0),
        stretch_range: Tuple[float, float] = (0.85, 1.15),
        gain_range: Tuple[float, float] = (-6.0, 6.0),
        use_noise: bool = True,
        use_pitch: bool = True,
        use_stretch: bool = True,
        use_gain: bool = True,
    ) -> None:
        self.p = p
        self.noise_snr_range = noise_snr_range
        self.pitch_range = pitch_range
        self.stretch_range = stretch_range
        self.gain_range = gain_range
        self.use_noise = use_noise
        self.use_pitch = use_pitch
        self.use_stretch = use_stretch
        self.use_gain = use_gain

    def __call__(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        if self.use_noise and random.random() < self.p:
            snr = random.uniform(*self.noise_snr_range)
            waveform = add_white_noise(waveform, snr_db=snr)

        if self.use_pitch and random.random() < self.p:
            n_steps = random.uniform(*self.pitch_range)
            waveform = pitch_shift(waveform, sr=sr, n_steps=n_steps)

        if self.use_stretch and random.random() < self.p:
            rate = random.uniform(*self.stretch_range)
            waveform = time_stretch(waveform, rate=rate)

        if self.use_gain and random.random() < self.p:
            waveform = random_gain(waveform, *self.gain_range)

        return waveform


# ─────────────── Full pipeline ───────────────

def preprocess(
    path: str,
    target_sr: int = 16000,
    max_duration: float = 5.0,
    min_duration: float = 0.5,
    trim: bool = True,
    normalize: bool = True,
    augmentor: Optional[AudioAugmentor] = None,
) -> Optional[np.ndarray]:
    """
    Full preprocessing pipeline for a single audio file.

    Returns None if the file is shorter than *min_duration* after trimming.
    """
    waveform, sr = load_audio(path, target_sr=target_sr)

    if trim:
        waveform = trim_silence(waveform)

    duration = len(waveform) / sr
    if duration < min_duration:
        logger.debug(f"Skipping {path}: duration {duration:.2f}s < min {min_duration}s")
        return None

    target_length = int(max_duration * sr)
    waveform = normalize_duration(waveform, target_length)

    if normalize:
        waveform = normalize_amplitude(waveform)

    if augmentor is not None:
        waveform = augmentor(waveform, sr)

    return waveform.astype(np.float32)


def batch_preprocess(
    paths: list,
    output_dir: str,
    target_sr: int = 16000,
    max_duration: float = 5.0,
    n_jobs: int = 4,
) -> dict:
    """
    Preprocess a list of audio files in parallel and save to *output_dir*.

    Args:
        paths: List of input audio file paths.
        output_dir: Directory to save processed .npy files.
        target_sr: Target sample rate.
        max_duration: Maximum clip duration in seconds.
        n_jobs: Number of parallel workers.

    Returns:
        Dict mapping original path → output .npy path (None if failed).
    """
    from joblib import Parallel, delayed

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _process(p: str):
        try:
            waveform = preprocess(p, target_sr=target_sr, max_duration=max_duration)
            if waveform is None:
                return p, None
            out_path = out_dir / (Path(p).stem + ".npy")
            np.save(out_path, waveform)
            return p, str(out_path)
        except Exception as e:
            logger.error(f"Error processing {p}: {e}")
            return p, None

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_process)(p) for p in paths
    )
    mapping = dict(results)
    n_ok = sum(v is not None for v in mapping.values())
    logger.info(f"Batch preprocessing: {n_ok}/{len(paths)} succeeded → {output_dir}")
    return mapping