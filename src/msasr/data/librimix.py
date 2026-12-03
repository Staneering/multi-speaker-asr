"""LibriMix dataset adapter.

LibriMix is an open-source benchmark for multi-speaker speech separation
and recognition. It is generated from LibriSpeech utterances mixed with
room impulses and noise, and ships with reference transcripts.

This module does **not** download LibriMix itself — it expects a local
extract laid out like:

        <root>/
            Libri2Mix/
                test/
                    mix_clean/  <mixture-id>.wav
                    s1/         <mixture-id>.wav   (speaker 1 reference)
                    s2/         <mixture-id>.wav   (speaker 2 reference)
            Libri3Mix/...   (three-speaker variant)

and discovers the (mixture, reference-text) pairs. If you don't have
LibriMix on hand, use :func:`list_sample_pairs` against the bundled
``data/sample_audio`` directory instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class LibriMixSample:
    """A single LibriMix utterance pair (mixture + ground-truth text)."""

    id: str
    mixture_path: Path
    reference_text: str

    def __post_init__(self) -> None:
        self.mixture_path = Path(self.mixture_path)


def discover_librimix(root: Path) -> Iterator[LibriMixSample]:
    """Yield LibriMix samples from a local extract.

    *mixture* files are discovered under ``Libri{2,3}Mix/test/mix_clean``
    and the matching reference text is the concatenation of the
    per-speaker transcripts found in the standard LibriMix metadata
    (``mix_clean.txt``). If that file is missing, the pair is skipped
    with a warning.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)

    for subset_dir in sorted(root.glob("Libri*Mix")):
        test_dir = subset_dir / "test"
        mix_dir = test_dir / "mix_clean"
        meta = test_dir / "mix_clean.txt"
        if not mix_dir.is_dir() or not meta.is_file():
            continue

        mapping = _load_metadata(meta)
        for wav in sorted(mix_dir.glob("*.wav")):
            mix_id = wav.stem
            if mix_id in mapping:
                yield LibriMixSample(id=mix_id,
                                     mixture_path=wav,
                                     reference_text=mapping[mix_id])


def _load_metadata(meta_path: Path) -> dict[str, str]:
    """Parse LibriMix's ``mix_clean.txt`` file into ``{id: text}``."""
    out: dict[str, str] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        mix_id, text = parts
        out[mix_id] = text.strip()
    return out


def list_sample_pairs(directory: Path) -> list[LibriMixSample]:
    """Discover ``(wav, txt)`` pairs under *directory*.

    For each ``<id>.wav`` the function looks for a sibling ``<id>.txt``
    reference file. Used to drive the bundled sample data shipped with
    the repo.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    samples: list[LibriMixSample] = []
    for wav in sorted(directory.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if txt.is_file():
            samples.append(LibriMixSample(
                id=wav.stem,
                mixture_path=wav,
                reference_text=txt.read_text(encoding="utf-8").strip(),
            ))
    return samples