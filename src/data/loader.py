"""
Audio dataset loader for RAVDESS and CREMA-D.

Parses filenames → emotion labels, speaker IDs, and intensity metadata.
Returns a unified pandas DataFrame with columns:
    path, emotion, emotion_id, speaker_id, dataset, intensity, gender
"""

import re
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────── RAVDESS ───────────────
# Filename format: 03-01-06-01-02-01-12.wav
# Field order:  modality-vocal_channel-emotion-intensity-statement-repetition-actor

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

RAVDESS_INTENSITY = {"01": "normal", "02": "strong"}

# ─────────────── CREMA-D ───────────────
# Filename format: 1001_DFA_ANG_XX.wav
# Field order:  actor_id-sentence-emotion-level

CREMAD_EMOTIONS = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "FEA": "fearful",
    "DIS": "disgust",
}

CREMAD_LEVELS = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}

# Unified label map (matches config.yaml)
UNIFIED_LABEL_MAP = {
    "neutral": 0,
    "happy": 1,
    "sad": 2,
    "angry": 3,
    "fearful": 4,
    "disgust": 5,
    "calm": 6,
    "surprised": 7,
}


def load_ravdess(data_dir: str) -> pd.DataFrame:
    """
    Recursively scan *data_dir* for RAVDESS .wav files and parse metadata.

    Args:
        data_dir: Root directory containing RAVDESS audio files.

    Returns:
        DataFrame with one row per audio file.
    """
    records = []
    audio_dir = Path(data_dir)

    wav_files = list(audio_dir.rglob("*.wav"))
    if not wav_files:
        logger.warning(f"No .wav files found under {data_dir}")
        return pd.DataFrame()

    for f in wav_files:
        parts = f.stem.split("-")
        if len(parts) != 7:
            logger.debug(f"Skipping non-RAVDESS file: {f.name}")
            continue

        emotion_code = parts[2]
        intensity_code = parts[3]
        actor_id = int(parts[6])
        gender = "female" if actor_id % 2 == 0 else "male"
        emotion = RAVDESS_EMOTIONS.get(emotion_code, "unknown")
        if emotion == "unknown":
            logger.debug(f"Unknown emotion code {emotion_code} in {f.name}")
            continue

        records.append(
            {
                "path": str(f),
                "emotion": emotion,
                "emotion_id": UNIFIED_LABEL_MAP.get(emotion, -1),
                "speaker_id": f"ravdess_{actor_id:02d}",
                "dataset": "RAVDESS",
                "intensity": RAVDESS_INTENSITY.get(intensity_code, "unknown"),
                "gender": gender,
            }
        )

    df = pd.DataFrame(records)
    logger.info(f"RAVDESS: loaded {len(df)} samples from {data_dir}")
    return df


def load_cremad(data_dir: str) -> pd.DataFrame:
    """
    Recursively scan *data_dir* for CREMA-D .wav files and parse metadata.

    Args:
        data_dir: Root directory containing CREMA-D audio files.

    Returns:
        DataFrame with one row per audio file.
    """
    records = []
    audio_dir = Path(data_dir)

    wav_files = list(audio_dir.rglob("*.wav"))
    if not wav_files:
        logger.warning(f"No .wav files found under {data_dir}")
        return pd.DataFrame()

    # Actor gender map (1001-1091; actors >1040 are female, rough heuristic)
    for f in wav_files:
        parts = f.stem.split("_")
        if len(parts) < 3:
            logger.debug(f"Skipping non-CREMA-D file: {f.name}")
            continue

        actor_id = int(parts[0])
        emotion_code = parts[2]
        level_code = parts[3] if len(parts) > 3 else "XX"
        gender = "female" if actor_id > 1040 else "male"
        emotion = CREMAD_EMOTIONS.get(emotion_code, "unknown")
        if emotion == "unknown":
            logger.debug(f"Unknown emotion code {emotion_code} in {f.name}")
            continue

        records.append(
            {
                "path": str(f),
                "emotion": emotion,
                "emotion_id": UNIFIED_LABEL_MAP.get(emotion, -1),
                "speaker_id": f"cremad_{actor_id}",
                "dataset": "CREMA-D",
                "intensity": CREMAD_LEVELS.get(level_code, "unspecified"),
                "gender": gender,
            }
        )

    df = pd.DataFrame(records)
    logger.info(f"CREMA-D: loaded {len(df)} samples from {data_dir}")
    return df


def load_all_datasets(
    ravdess_dir: Optional[str] = None,
    cremad_dir: Optional[str] = None,
    metadata_cache: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load and merge RAVDESS and CREMA-D, optionally caching to CSV.

    Args:
        ravdess_dir: Path to RAVDESS root directory.
        cremad_dir: Path to CREMA-D root directory.
        metadata_cache: If given, load from this CSV if it exists,
                        otherwise write it after loading.

    Returns:
        Combined DataFrame with unified schema.
    """
    if metadata_cache and Path(metadata_cache).exists():
        df = pd.read_csv(metadata_cache)
        logger.info(f"Loaded cached metadata from {metadata_cache} ({len(df)} rows)")
        return df

    dfs = []
    if ravdess_dir:
        dfs.append(load_ravdess(ravdess_dir))
    # Auto detect CREMA-D directly in raw folder
    if Path(ravdess_dir).glob("*_*.wav"):
        crema_files = list(Path(ravdess_dir).glob("*_*.wav"))
        if len(crema_files) > 0:
            dfs.append(load_cremad(ravdess_dir))
            logger.info(
                f"CREMA-D: auto-detected {len(crema_files)} files in {ravdess_dir}"
            )

    if not dfs:
        raise ValueError(
            "No dataset directories found! Please add RAVDESS/CREMA-D audio files in data/raw folder."
        )

    df = pd.concat(dfs, ignore_index=True)

    if "emotion_id" not in df.columns:
        raise ValueError(
            "Loaded datasets have no emotion_id column. Check audio file naming format."
        )

    df = df[df["emotion_id"] >= 0].reset_index(drop=True)

    # Deterministic shuffle for reproducibility
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if metadata_cache:
        Path(metadata_cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(metadata_cache, index=False)
        logger.info(f"Metadata cached to {metadata_cache}")

    logger.info(
        f"Total dataset: {len(df)} samples across "
        f"{df['emotion'].nunique()} emotions, "
        f"{df['speaker_id'].nunique()} speakers"
    )
    return df


def get_class_weights(df: pd.DataFrame) -> np.ndarray:
    """
    Compute inverse-frequency class weights for imbalanced datasets.

    Args:
        df: DataFrame with an 'emotion_id' column.

    Returns:
        Array of shape (n_classes,) with weights normalized to mean=1.
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = sorted(df["emotion_id"].unique())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(classes),
        y=df["emotion_id"].values,
    )
    return weights


def train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    speaker_independent: bool = True,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/val/test subsets.

    When *speaker_independent=True* (recommended), no speaker appears in more
    than one split — prevents data leakage through speaker identity.

    Args:
        df: Full metadata DataFrame.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for test.
        speaker_independent: If True, split by speaker ID.
        random_state: Random seed.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = np.random.default_rng(random_state)

    if speaker_independent:
        speakers = df["speaker_id"].unique()
        rng.shuffle(speakers)
        n = len(speakers)
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        test_spk = set(speakers[:n_test])
        val_spk = set(speakers[n_test : n_test + n_val])
        train_spk = set(speakers[n_test + n_val :])

        train = df[df["speaker_id"].isin(train_spk)].reset_index(drop=True)
        val = df[df["speaker_id"].isin(val_spk)].reset_index(drop=True)
        test = df[df["speaker_id"].isin(test_spk)].reset_index(drop=True)
    else:
        from sklearn.model_selection import train_test_split

        train, temp = train_test_split(
            df,
            test_size=(1 - train_ratio),
            random_state=random_state,
            stratify=df["emotion_id"],
        )
        val_size = val_ratio / (val_ratio + test_ratio)
        val, test = train_test_split(
            temp,
            test_size=(1 - val_size),
            random_state=random_state,
            stratify=temp["emotion_id"],
        )

    logger.info(
        f"Split → train={len(train)}, val={len(val)}, test={len(test)} "
        f"(speaker_independent={speaker_independent})"
    )
    return train, val, test
