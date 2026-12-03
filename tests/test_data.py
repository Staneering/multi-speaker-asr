"""Tests for the dataset helpers."""
from pathlib import Path

import numpy as np
import soundfile as sf

from msasr.data import discover_librimix, list_sample_pairs


def test_list_sample_pairs_finds_matching_txt(tmp_path: Path):
    sr = 16_000
    wav_path = tmp_path / "a.wav"
    sf.write(wav_path, np.zeros(sr, dtype=np.float32), sr)
    (tmp_path / "a.txt").write_text("reference text", encoding="utf-8")
    (tmp_path / "orphan.wav").write_bytes(b"")
    pairs = list_sample_pairs(tmp_path)
    assert len(pairs) == 1
    assert pairs[0].id == "a"
    assert pairs[0].reference_text == "reference text"


def test_discover_librimix_finds_test_subdir(tmp_path: Path):
    root = tmp_path / "LibriMix"
    test_dir = root / "Libri2Mix" / "test"
    mix_dir = test_dir / "mix_clean"
    mix_dir.mkdir(parents=True)
    sf.write(mix_dir / "mix_001.wav", np.zeros(16_000, dtype=np.float32), 16_000)
    (test_dir / "mix_clean.txt").write_text("mix_001 hello world", encoding="utf-8")

    pairs = list(discover_librimix(root))
    assert len(pairs) == 1
    assert pairs[0].id == "mix_001"
    assert pairs[0].reference_text == "hello world"