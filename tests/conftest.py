"""Shared pytest fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from msasr.audio import AudioRecord


@pytest.fixture
def sine_16k() -> AudioRecord:
    """A 1-second 440 Hz mono sine wave at 16 kHz."""
    sr = 16_000
    t = np.arange(sr) / sr
    wave = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return AudioRecord(audio=wave, sample_rate=sr)