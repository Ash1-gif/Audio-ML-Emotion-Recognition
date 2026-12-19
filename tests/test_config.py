"""Regression tests for environment overrides in the YAML config loader."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.utils.config import load_config


class ConfigOverrideTests(unittest.TestCase):
    def load(self, **environment):
        with patch.dict(os.environ, environment, clear=True):
            return load_config()

    def test_updates_sample_rate_without_inventing_a_subtree(self):
        config = self.load(APP_AUDIO_SAMPLE_RATE="22050")
        self.assertEqual(config.audio.sample_rate, 22050)
        self.assertNotIn("sample", config.audio)

    def test_updates_simple_key(self):
        self.assertEqual(self.load(APP_PROJECT_SEED="7").project.seed, 7)

    def test_ignores_unknown_keys_without_creating_or_clobbering_settings(self):
        config = self.load(APP_AUDIO_TYPO="ignored", APP_AUDIO_CHANNELS_EXTRA="ignored")
        self.assertEqual(config.audio, self.load().audio)

    def test_matches_underscores_at_multiple_levels_and_keeps_yaml_key_case(self):
        config = self.load(
            APP_ACOUSTIC_FEATURES_INCLUDE_DELTA="false",
            APP_TRAINING_SCHEDULER_T_MAX="25",
        )
        self.assertIs(config.acoustic_features.include_delta, False)
        self.assertEqual(config.training.scheduler.T_max, 25)

    def test_prefers_longer_existing_key_when_two_paths_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                "audio:\n  sample_rate: 16000\n  sample:\n    rate: 8000\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"APP_AUDIO_SAMPLE_RATE": "22050"}, clear=True):
                config = load_config(str(path))
        self.assertEqual(config.audio.sample_rate, 22050)
        self.assertEqual(config.audio.sample.rate, 8000)
