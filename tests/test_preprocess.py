"""Tests for the preprocessing pipeline."""
import numpy as np
import pytest

from msasr.audio import AudioRecord
from msasr.preprocess import PreprocessConfig, preprocess


def test_resamples_to_target(sine_16k):
    cfg = PreprocessConfig(target_sample_rate=8_000, normalize=False, trim_silence=False)
    out = preprocess(sine_16k, cfg)
    assert out.sample_rate == 8_000
    assert len(out.audio) == 8_000


def test_normalizes_peak(sine_16k):
    cfg = PreprocessConfig(normalize=True, trim_silence=False, peak_target_dbfs=-3.0)
    out = preprocess(sine_16k, cfg)
    assert np.max(np.abs(out.audio)) == pytest.approx(10 ** (-3 / 20), rel=1e-3)


def test_rejects_short_audio():
    short = AudioRecord(audio=np.zeros(100, dtype=np.float32), sample_rate=16_000)
    with pytest.raises(ValueError, match="too short"):
        preprocess(short)


def test_trims_silence():
    sr = 16_000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    padded = np.concatenate([np.zeros(sr, dtype=np.float32),
                             tone.astype(np.float32),
                             np.zeros(sr, dtype=np.float32)])
    out = preprocess(AudioRecord(audio=padded, sample_rate=sr),
                     PreprocessConfig(trim_silence=True))
    assert len(out.audio) < len(padded)
    assert len(out.audio) > 0


def test_stereo_is_mixed_down():
    sr = 16_000
    stereo = np.stack([np.ones(sr, dtype=np.float32),
                       np.ones(sr, dtype=np.float32)], axis=-1)
    out = preprocess(AudioRecord(audio=stereo, sample_rate=sr),
                     PreprocessConfig(normalize=False, trim_silence=False))
    assert out.audio.ndim == 1