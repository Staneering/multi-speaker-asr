"""Generate LibriMix-style multi-speaker mixtures from the LibriSpeech parquet.

This script reads the openslr/librispeech_asr parquet (already downloaded to
data/raw/librispeech/) and generates N two-speaker mixtures, writing each
as a 16 kHz mono WAV alongside its ground-truth transcript.

Usage
-----
    python -m msasr.data.librimix_generator --n-pairs 100 --output data/raw/mixtures
"""
from __future__ import annotations

import argparse
import io
import logging
import random
import struct
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import soundfile as sf
from .librimix import LibriMixSample

log = logging.getLogger(__name__)


def _decode_flac_to_samples(audio_dict: dict) -> tuple[np.ndarray, int]:
    """Decode a {'bytes': ...} or {'path': ...} dict into float32 samples at 16 kHz."""
    import librosa

    if "bytes" in audio_dict and audio_dict["bytes"]:
        bio = io.BytesIO(audio_dict["bytes"])
        # soundfile auto-detects format from bytes — do NOT pass format=
        samples, sr = sf.read(bio, always_2d=False, dtype="float32")
    elif "path" in audio_dict and audio_dict["path"]:
        samples, sr = sf.read(audio_dict["path"], always_2d=False, dtype="float32")
    else:
        raise ValueError(f"Unsupported audio dict: {audio_dict}")

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=-1)

    if sr != 16_000:
        samples = librosa.resample(samples, orig_sr=sr, target_sr=16_000)
        sr = 16_000
    return samples, sr


def _mix_two(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mix two same-length waveforms at equal RMS, peak-normalise to -1 dBFS."""
    target_dbfs = -1.0
    target_rms = 10 ** (target_dbfs / 20.0)

    # RMS normalize each independently
    rms_a = np.sqrt(np.mean(a ** 2)) or 1e-9
    rms_b = np.sqrt(np.mean(b ** 2)) or 1e-9

    a_n = a * (target_rms / rms_a)
    b_n = b * (target_rms / rms_b)

    mixed = a_n + b_n
    peak = float(np.max(np.abs(mixed)))
    if peak > 0:
        mixed = mixed * (target_rms / peak)
    return mixed.astype(np.float32)


def generate(
    parquet_path: Path,
    output_dir: Path,
    n_pairs: int = 100,
    seed: int = 42,
    min_duration_s: float = 2.0,
    max_duration_s: float = 30.0,
    limit_per_speaker: int = 5,
) -> list[dict]:
    """Generate LibriMix-style two-speaker pairs and write WAV + TXT to output_dir.

    Returns a list of dicts with keys: id, wav_path, text_a, text_b, text_combined.
    """
    random.seed(seed)
    np.random.seed(seed)

    log.info("Loading parquet from %s …", parquet_path)
    df = pd.read_parquet(parquet_path)
    log.info("Loaded %d utterances, %d speakers", len(df), df["speaker_id"].nunique())

    # Pre-decode all audio into memory once (the parquet is ~334 MB, manageable)
    log.info("Decoding audio for all utterances …")
    samples_list: list[np.ndarray] = []
    sr_list: list[int] = []
    valid_mask: list[bool] = []

    for _, row in df.iterrows():
        try:
            samples, sr = _decode_flac_to_samples(row["audio"])
            dur = len(samples) / sr
            ok = (min_duration_s <= dur <= max_duration_s)
        except Exception as exc:
            log.warning("  decode error for %s: %s", row["id"], exc)
            samples = np.zeros(16_000, np.float32)
            sr = 16_000
            ok = False
        samples_list.append(samples)
        sr_list.append(sr)
        valid_mask.append(ok)

    df = df.copy()
    df["_samples"] = samples_list
    df["_sr"] = sr_list
    df["_valid"] = valid_mask

    # Build per-speaker utterance pools
    by_speaker: dict[int, list[pd.Series]] = {}
    for _, row in df.iterrows():
        if not row["_valid"]:
            continue
        by_speaker.setdefault(row["speaker_id"], []).append(row)

    # Remove speakers with fewer than 2 valid utterances
    by_speaker = {k: v for k, v in by_speaker.items() if len(v) >= 2}
    speaker_ids = list(by_speaker.keys())
    log.info("Valid speakers (>=2 utts): %d", len(speaker_ids))

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    pair_id = 0

    for _ in range(n_pairs):
        # Pick two different speakers
        a_id, b_id = random.sample(speaker_ids, 2)

        # Pick one utterance from each (up to limit_per_speaker)
        utts_a = random.sample(by_speaker[a_id], min(limit_per_speaker, len(by_speaker[a_id])))
        utts_b = random.sample(by_speaker[b_id], min(limit_per_speaker, len(by_speaker[b_id])))

        row_a = random.choice(utts_a)
        row_b = random.choice(utts_b)

        s_a = row_a["_samples"]
        s_b = row_b["_samples"]
        sr = row_a["_sr"]

        # Trim/pad to the same length (pad shorter with silence)
        max_len = max(len(s_a), len(s_b))
        s_a = np.pad(s_a, (0, max_len - len(s_a)))
        s_b = np.pad(s_b, (0, max_len - len(s_b)))

        mixed = _mix_two(s_a, s_b)

        # Write WAV
        wav_path = output_dir / f"mix_{pair_id:04d}.wav"
        sf.write(str(wav_path), mixed, sr)

        # Combined reference text
        ref_text = (row_a["text"] + " " + row_b["text"]).strip()

        txt_path = wav_path.with_suffix(".txt")
        txt_path.write_text(ref_text, encoding="utf-8")

        results.append({
            "id": f"mix_{pair_id:04d}",
            "wav_path": wav_path,
            "text_a": row_a["text"],
            "text_b": row_b["text"],
            "text_combined": ref_text,
            "speaker_a": a_id,
            "speaker_b": b_id,
            "utt_id_a": row_a["id"],
            "utt_id_b": row_b["id"],
        })
        pair_id += 1

        if pair_id % 10 == 0:
            log.info("  generated %d / %d pairs", pair_id, n_pairs)

    log.info("Done — wrote %d mixtures to %s", pair_id, output_dir)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate LibriMix-style 2-speaker mixtures")
    parser.add_argument("--parquet", default="data/raw/librispeech/all/test.clean/0000.parquet",
                        help="Path to the LibriSpeech parquet file")
    parser.add_argument("--output", default="data/raw/mixtures",
                        help="Directory to write mixture WAV + TXT files")
    parser.add_argument("--n-pairs", type=int, default=100,
                        help="Number of 2-speaker mixtures to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")

    generate(Path(args.parquet), Path(args.output), n_pairs=args.n_pairs, seed=args.seed)
    return 0


def discover(directory: Path) -> list[LibriMixSample]:
    """Find all generated mixture WAV + TXT pairs under *directory*.

    Works for both the output of :func:`generate` and the bundled
    ``data/sample_audio`` directory.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    samples: list[LibriMixSample] = []
    for wav in sorted(directory.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        samples.append(LibriMixSample(
            id=wav.stem,
            mixture_path=wav,
            reference_text=txt.read_text(encoding="utf-8").strip() if txt.is_file() else "",
        ))
    return samples


if __name__ == "__main__":
    raise SystemExit(main())
