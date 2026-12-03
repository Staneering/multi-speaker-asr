"""Audio preprocessing pipeline.

Functions in this module transform an :class:`~msasr.audio.AudioRecord`
into a Whisper-ready waveform:

* resample to the target sample rate (16 kHz by default)
* mix down to a single channel
* normalise amplitude (peak or RMS-based)
* trim leading / trailing silence
* reject files that are too short to be useful
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..audio import AudioRecord

log = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    target_sample_rate: int = 16_000
    mono: bool = True
    normalize: bool = True
    trim_silence: bool = True
    min_duration_s: float = 0.5
    max_duration_s: float = 300.0
    silence_top_db: float = 30.0
    peak_target_dbfs: float = -3.0

    def __post_init__(self) -> None:
        if self.target_sample_rate <= 0:
            raise ValueError("target_sample_rate must be positive")


def preprocess(record: AudioRecord, cfg: PreprocessConfig | None = None) -> AudioRecord:
    """Apply the configured preprocessing pipeline to *record*."""
    cfg = cfg or PreprocessConfig()
    audio, sr = record.audio, record.sample_rate

    # --- resample -----------------------------------------------------------
    if sr != cfg.target_sample_rate:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=cfg.target_sample_rate)
        sr = cfg.target_sample_rate
        log.debug("resampled to %d Hz", sr)

    # --- mono (defensive, in case upstream returned multi-channel) ---------
    if cfg.mono and audio.ndim > 1:
        audio = audio.mean(axis=-1)

    # --- duration guard -----------------------------------------------------
    duration = len(audio) / sr
    if duration < cfg.min_duration_s:
        raise ValueError(
            f"Audio too short: {duration:.2f}s < {cfg.min_duration_s:.2f}s "
            f"({record.source_path})"
        )
    if duration > cfg.max_duration_s:
        log.warning("clipping long audio to %.0fs (was %.1fs)", cfg.max_duration_s, duration)
        audio = audio[: int(cfg.max_duration_s * sr)]

    # --- silence trim -------------------------------------------------------
    if cfg.trim_silence:
        import librosa

        trimmed, _ = librosa.effects.trim(audio, top_db=cfg.silence_top_db)
        if len(trimmed) > 0:
            audio = trimmed

    # --- normalise ----------------------------------------------------------
    if cfg.normalize:
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 0:
            target = 10 ** (cfg.peak_target_dbfs / 20.0)
            audio = audio * (target / peak)

    return AudioRecord(audio=audio.astype(np.float32, copy=False),
                       sample_rate=sr,
                       source_path=record.source_path)