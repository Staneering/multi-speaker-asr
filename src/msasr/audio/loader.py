"""Audio loading helpers.

We keep audio loading deliberately small — Whisper expects 16 kHz mono
float32 waveforms, so the loader returns exactly that shape and lets the
preprocessing module decide whether to resample / normalise further.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

PathLike = Union[str, os.PathLike]


def _find_ffmpeg() -> Optional[Path]:
    """Locate an ffmpeg binary on the system.

    Tries common Windows install locations, then ``ffmpeg`` on PATH.
    Returns None when nothing is found.
    """
    # Directories where winget / official installers place ffmpeg
    search_paths = [
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
        r"D:\Program Files\ffmpeg\bin\ffmpeg.exe",
        # winget installs under a packages subtree — scan broadly
        *Path(r"C:/Users/HomePC/AppData/Local/Microsoft/WinGet/Packages").glob(
            "**/ffmpeg.exe"
        ),
        *Path(r"C:/Users/Public").rglob("ffmpeg.exe"),
        *Path(r"C:/Windows/System32").glob("ffmpeg.exe"),
        *Path(r"C:/Windows/SysWOW64").glob("ffmpeg.exe"),
    ]

    for p in search_paths:
        if isinstance(p, str):
            p = Path(p)
        if p.is_file():
            return p

    # Check PATH
    on_path = shutil.which("ffmpeg")
    if on_path:
        return Path(on_path)

    return None


FFMPEG_BIN = _find_ffmpeg()


def _ffmpeg_decode(path: Path) -> tuple[np.ndarray, int]:
    """Decode *path* with ffmpeg to mono float32 PCM at the source sample rate.

    Returns ``(samples, source_sr)``. Resampling to a target rate is handled
    by the caller so librosa can do it (more robust than letting ffmpeg
    resample, which occasionally mis-detects the input rate for some
    containers).
    """
    global FFMPEG_BIN
    if FFMPEG_BIN is None:
        raise RuntimeError(
            f"Cannot decode {path}: ffmpeg is required but was not found.\n\n"
            "Install it with one of:\n"
            "  • winget install Gyan.FFmpeg  (recommended)\n"
            "  • choco install ffmpeg\n"
            "  • download from https://www.gyan.dev/ffmpeg/builds/\n\n"
            "After installing, restart your shell so the new PATH is visible."
        )

    # Probe the source sample rate via ffprobe-style metadata so we don't have
    # to trust the demuxer. ``ffmpeg -i`` prints the detected rate to stderr.
    probe = subprocess.run(
        [str(FFMPEG_BIN), "-hide_banner", "-i", str(path)],
        capture_output=True,
        check=False,
    )
    import re as _re

    m = _re.search(rb"(\d+)\s*Hz", probe.stderr)
    if not m:
        # Fall back to assuming 16 kHz if we can't parse the rate
        source_sr = 16_000
    else:
        source_sr = int(m.group(1))

    result = subprocess.run(
        [
            str(FFMPEG_BIN),
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(path),
            "-vn",                  # drop any video streams
            "-ac", "1",             # mono
            "-f", "f32le",          # float32 little-endian PCM on stdout
            "-c:a", "pcm_f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        msg = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed for {path}: {msg}")

    raw = result.stdout
    n_samples = len(raw) // 4              # 4 bytes per float32
    audio = np.frombuffer(raw[: n_samples * 4], dtype=np.float32)
    return audio, source_sr


@dataclass
class AudioRecord:
    """A piece of audio ready for the pipeline.

    Attributes
    ----------
    audio : np.ndarray
        Mono float32 waveform, shape ``(n_samples,)``.
    sample_rate : int
        Sample rate in Hz (e.g. 16 000).
    source_path : Optional[Path]
        Where the audio came from on disk, if any.
    """

    audio: np.ndarray
    sample_rate: int
    source_path: Optional[Path] = None

    @property
    def duration(self) -> float:
        return len(self.audio) / float(self.sample_rate) if self.sample_rate else 0.0


def _read_with_soundfile(path: PathLike) -> tuple[np.ndarray, int]:
    """Read an audio file with soundfile, falling back to pydub/ffmpeg if needed."""
    import soundfile as sf

    audio, sr = sf.read(str(path), always_2d=False, dtype="float32")
    return np.asarray(audio, dtype=np.float32), int(sr)


def load_audio_file(path: PathLike, target_sr: int = 16_000) -> AudioRecord:
    """Load a single audio file and return it at the requested sample rate.

    The function:

    * decodes WAV / FLAC / OGG natively via soundfile,
    * decodes MP3 / M4A / AAC / WMA and any other compressed format via a
      direct ffmpeg subprocess (no pydub dependency, so it works without
      the ``pyaudioop`` stdlib module that pydub <0.25.2 needs),
    * converts multi-channel audio to mono by averaging,
    * resamples with librosa when the source sample rate differs.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    suffix = path.suffix.lower()
    # Compressed/container formats that soundfile can't decode natively.
    needs_ffmpeg = suffix in {
        ".mp3", ".m4a", ".aac", ".wma",
        ".mp4", ".mov", ".mkv", ".webm", ".opus",
        ".amr", ".3gp",
    }

    if needs_ffmpeg:
        audio, sr = _ffmpeg_decode(path)
    else:
        try:
            audio, sr = _read_with_soundfile(path)
        except Exception:
            # soundfile raised — try ffmpeg as a fallback before giving up.
            # This handles oddball WAVs (e.g. with compressed ext codecs).
            audio, sr = _ffmpeg_decode(path)

    # mono conversion
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # resample if needed
    if sr != target_sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return AudioRecord(audio=audio.astype(np.float32, copy=False),
                       sample_rate=sr,
                       source_path=path)


def _has_native_support(suffix: str) -> bool:
    return suffix.lower() in {".wav", ".flac", ".ogg", ".oga"}


def _read_with_pydub(path: PathLike) -> tuple[np.ndarray, int]:
    """Decode via pydub. Kept only as a last-resort fallback for environments
    where ffmpeg is unreachable on PATH and soundfile can't read the file.
    Modern pydub (>=0.25.2) vendors its own audioop in C, so this rarely fires.
    """
    from pydub import AudioSegment

    seg = AudioSegment.from_file(str(path))
    seg = seg.set_channels(1).set_sample_width(2)  # mono, 16-bit
    samples = np.array(seg.get_array_of_samples(), dtype=np.int16)
    audio = (samples / 32768.0).astype(np.float32)
    return audio, seg.frame_rate


def load_audio(audio: np.ndarray, sample_rate: int) -> AudioRecord:
    """Wrap an already-decoded waveform in an :class:`AudioRecord`."""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return AudioRecord(audio=audio.astype(np.float32, copy=False), sample_rate=int(sample_rate))


def iter_audio_directory(directory: PathLike, pattern: str = "*.wav") -> Iterable[AudioRecord]:
    """Yield :class:`AudioRecord` for every file under *directory* matching *pattern*."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    for p in sorted(directory.glob(pattern)):
        yield load_audio_file(p)