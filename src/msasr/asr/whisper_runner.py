"""Whisper-backed ASR runner."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..audio import AudioRecord

log = logging.getLogger(__name__)


@dataclass
class TranscribeConfig:
    model: str = "base"
    device: str = "cpu"           # cpu | cuda
    language: str = "en"
    task: str = "transcribe"      # transcribe | translate
    beam_size: int = 5
    vad_filter: bool = False      # multi-speaker audio benefits from passing the full signal
    fp16: bool = False            # CPU cannot use fp16

    def __post_init__(self) -> None:
        if self.task not in {"transcribe", "translate"}:
            raise ValueError(f"Unsupported task: {self.task}")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {self.device}")


@dataclass
class TranscribeResult:
    text: str
    segments: list[dict] = field(default_factory=list)
    language: Optional[str] = None
    raw: Optional[dict] = None

    @property
    def has_text(self) -> bool:
        return bool(self.text.strip())


_model_cache: dict[str, "object"] = {}


def _load_model(cfg: TranscribeConfig):
    """Load (and cache) a Whisper model."""
    key = f"{cfg.model}:{cfg.device}"
    if key in _model_cache:
        return _model_cache[key]

    import whisper  # openai-whisper

    log.info("loading Whisper model %s on %s", cfg.model, cfg.device)
    model = whisper.load_model(cfg.model, device=cfg.device)
    _model_cache[key] = model
    return model


def transcribe(
    record: AudioRecord,
    cfg: Optional[TranscribeConfig] = None,
    *,
    initial_prompt: Optional[str] = None,
) -> TranscribeResult:
    """Run Whisper on a single :class:`AudioRecord` and return its text."""
    cfg = cfg or TranscribeConfig()
    model = _load_model(cfg)

    # Whisper expects float32 mono at 16 kHz; the preprocessor guarantees
    # exactly that shape.
    audio = np.asarray(record.audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    # environment knobs that influence Whisper's runtime
    if cfg.fp16 and cfg.device == "cpu":
        log.warning("fp16 requested on CPU; disabling")

    decode_options = {
        "task": cfg.task,
        "language": cfg.language,
        "beam_size": cfg.beam_size,
        "fp16": bool(cfg.fp16 and cfg.device == "cuda"),
        "condition_on_previous_text": True,
    }
    if initial_prompt:
        decode_options["initial_prompt"] = initial_prompt

    log.debug("decoding with options=%s", {k: v for k, v in decode_options.items()
                                            if k != "initial_prompt"})
    result = model.transcribe(audio, **decode_options)

    text = (result.get("text") or "").strip()
    segments = list(result.get("segments") or [])
    language = result.get("language")

    return TranscribeResult(text=text, segments=segments, language=language, raw=result)


def transcribe_file(
    path: os.PathLike,
    cfg: Optional[TranscribeConfig] = None,
    *,
    initial_prompt: Optional[str] = None,
) -> TranscribeResult:
    """Convenience wrapper: load + transcribe a file in one call."""
    from ..audio import load_audio_file
    from ..preprocess import preprocess, PreprocessConfig

    record = load_audio_file(path, target_sr=16_000)
    record = preprocess(record)
    return transcribe(record, cfg=cfg, initial_prompt=initial_prompt)