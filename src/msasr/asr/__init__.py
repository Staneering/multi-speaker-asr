"""Speech recognition backends.

Currently exposes a single :func:`transcribe` helper that wraps the
``openai-whisper`` package. Whisper was chosen because:

* it is a strong end-to-end transformer ASR,
* it is robust to multi-speaker inputs without explicit separation,
* it is small enough to run on a CPU at the ``tiny`` / ``base`` sizes.
"""

from .whisper_runner import TranscribeConfig, TranscribeResult, transcribe

__all__ = ["TranscribeConfig", "TranscribeResult", "transcribe"]