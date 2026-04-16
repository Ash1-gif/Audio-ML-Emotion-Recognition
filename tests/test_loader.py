"""
tests/test_loader.py — Unit tests for dataset parsing and splitting.
"""

import tempfile
import shutil
from pathlib import Path
import numpy as np
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import (
    load_ravdess,
    load_cremad,
    get_class_weights,
    train_val_test_split,
    UNIFIED_LABEL_MAP,
)


# ─────────────── Fixtures: synthetic audio file trees ───────────────

@pytest.fixture
def ravdess_dir(tmp_path):
    """Create a minimal fake RAVDESS directory with properly-named files."""
    audio_dir = tmp_path / "RAVDESS"
    audio_dir.mkdir()
    # Format: modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav
    files = [
        "03-01-01-01-01-01-01.wav",  # neutral, actor 1 (male)
        "03-01-03-01-01-01-02.wav",  # happy,   actor 2 (female)
        "03-01-04-01-01-01-03.wav",  # sad,     actor 3 (male)
        "03-01-05-01-01-01-04.wav",  # angry,   actor 4 (female)
        "03-01-06-01-01-01-05.wav",  # fearful, actor 5 (male)
    ]
    for f in files:
        (audio_dir / f).write_bytes(b"RIFF")  # Minimal stub — just needs to exist
    return str(audio_dir)


@pytest.fixture
def cremad_dir(tmp_path):
    """Create a minimal fake CREMA-D directory with properly-named files."""
    audio_dir = tmp_path / "CREMA-D"
    audio_dir.mkdir()
    files = [
        "1001_DFA_NEU_XX.wav",   # neutral
        "1002_IEO_HAP_HI.wav",   # happy
        "1003_IOM_SAD_LO.wav",   # sad
        "1041_IOM_ANG_MD.wav",   # angry,  actor > 1040 → female
        "1005_DFA_FEA_XX.wav",   # fearful
    ]
    for f in files:
        (audio_dir / f).write_bytes(b"RIFF")
    return str(audio_dir)


# ─────────────── RAVDESS parser ───────────────

class TestLoadRAVDESS:
    def test_correct_row_count(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert len(df) == 5

    def test_expected_columns(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        for col in ("path", "emotion", "emotion_id", "speaker_id", "dataset", "intensity", "gender"):
            assert col in df.columns

    def test_dataset_label(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert (df["dataset"] == "RAVDESS").all()

    def test_gender_inferred(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        # Actor 1 → odd → male
        male = df[df["speaker_id"] == "ravdess_01"]
        assert male["gender"].values[0] == "male"
        # Actor 2 → even → female
        female = df[df["speaker_id"] == "ravdess_02"]
        assert female["gender"].values[0] == "female"

    def test_emotion_ids_valid(self, ravdess_dir):
        df = load_ravdess(ravdess_dir)
        assert (df["emotion_id"] >= 0).all()

    def test_empty_directory(self, tmp_path):
        empty = str(tmp_path / "empty")
        Path(empty).mkdir()
        df = load_ravdess(empty)
        assert len(df) == 0

    def test_ignores_non_ravdess_files(self, tmp_path):
        d = tmp_path / "mixed"
        d.mkdir()
        (d / "random_file.wav").write_bytes(b"x")
        (d / "03-01-03-01-01-01-01.wav").write_bytes(b"x")
        df = load_ravdess(str(d))
        assert len(df) == 1


# ─────────────── CREMA-D parser ───────────────

class TestLoadCREMAD:
    def test_correct_row_count(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert len(df) == 5

    def test_dataset_label(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert (df["dataset"] == "CREMA-D").all()

    def test_gender_inferred(self, cremad_dir):
        df = load_cremad(cremad_dir)
        # Actor 1041 > 1040 → female
        female = df[df["speaker_id"] == "cremad_1041"]
        assert female["gender"].values[0] == "female"

    def test_emotion_ids_valid(self, cremad_dir):
        df = load_cremad(cremad_dir)
        assert (df["emotion_id"] >= 0).all()


# ─────────────── Label map ───────────────

class TestUnifiedLabelMap:
    def test_all_emotions_present(self):
        expected = {"neutral", "happy", "sad", "angry", "fearful", "disgust", "calm", "surprised"}
        assert set(UNIFIED_LABEL_MAP.keys()) == expected

    def test_ids_are_unique(self):
        ids = list(UNIFIED_LABEL_MAP.values())
        assert len(ids) == len(set(ids))

    def test_ids_start_at_zero(self):
        assert min(UNIFIED_LABEL_MAP.values()) == 0


# ─────────────── Class weights ───────────────

class TestGetClassWeights:
    def test_returns_array(self, ravdess_dir):
        import pandas as pd
        df = load_ravdess(ravdess_dir)
        weights = get_class_weights(df)
        assert isinstance(weights, np.ndarray)
        assert len(weights) == df["emotion_id"].nunique()

    def test_minority_class_has_higher_weight(self):
        import pandas as pd
        # Create an imbalanced DataFrame
        df = pd.DataFrame({
            "emotion_id": [0] * 90 + [1] * 10,   # Class 0 = majority
        })
        weights = get_class_weights(df)
        assert weights[1] > weights[0]


# ─────────────── Train/val/test split ───────────────

class TestTrainValTestSplit:
    @pytest.fixture
    def combined_df(self, ravdess_dir, cremad_dir):
        import pandas as pd
        df_r = load_ravdess(ravdess_dir)
        df_c = load_cremad(cremad_dir)
        return pd.concat([df_r, df_c], ignore_index=True)

    def test_sizes_sum_to_total(self, combined_df):
        train, val, test = train_val_test_split(
            combined_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
            speaker_independent=True,
        )
        assert len(train) + len(val) + len(test) == len(combined_df)

    def test_speaker_independence(self, combined_df):
        train, val, test = train_val_test_split(
            combined_df, speaker_independent=True
        )
        train_spk = set(train["speaker_id"])
        val_spk = set(val["speaker_id"])
        test_spk = set(test["speaker_id"])
        # No speaker should appear in more than one split
        assert len(train_spk & val_spk) == 0
        assert len(train_spk & test_spk) == 0
        assert len(val_spk & test_spk) == 0

    def test_non_speaker_independent(self, combined_df):
        train, val, test = train_val_test_split(
            combined_df, speaker_independent=False
        )
        assert len(train) + len(val) + len(test) == len(combined_df)

    def test_deterministic(self, combined_df):
        t1, v1, te1 = train_val_test_split(combined_df, random_state=42)
        t2, v2, te2 = train_val_test_split(combined_df, random_state=42)
        assert list(t1["path"]) == list(t2["path"])