"""
tests/conftest.py — Shared pytest fixtures available to all test modules.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Make src importable from any working directory
sys.path.insert(0, str(Path(__file__).parent.parent))

SR = 16000


@pytest.fixture(scope="session")
def sample_rate():
    return SR


@pytest.fixture(scope="session")
def short_sine():
    """0.5-second 440 Hz sine wave."""
    t = np.linspace(0, 0.5, int(SR * 0.5), endpoint=False)
    return np.sin(2 * np.pi * 440 * t).astype(np.float32)


@pytest.fixture(scope="session")
def one_second_sine():
    """1-second 220 Hz sine wave."""
    t = np.linspace(0, 1.0, SR, endpoint=False)
    return np.sin(2 * np.pi * 220 * t).astype(np.float32)


@pytest.fixture(scope="session")
def two_second_sine():
    """2-second multi-tone signal (220 Hz + 440 Hz + 880 Hz)."""
    t = np.linspace(0, 2.0, SR * 2, endpoint=False)
    signal = (
        np.sin(2 * np.pi * 220 * t)
        + 0.5 * np.sin(2 * np.pi * 440 * t)
        + 0.25 * np.sin(2 * np.pi * 880 * t)
    )
    return (signal / signal.max()).astype(np.float32)


@pytest.fixture(scope="session")
def silence():
    """2 seconds of silence."""
    return np.zeros(SR * 2, dtype=np.float32)