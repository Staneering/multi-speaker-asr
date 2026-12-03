"""CLI orchestrator: run the full 6-stage pipeline.

Examples
--------
Run on the bundled sample::

    python -m msasr.pipeline --audio data/sample_audio --output outputs

Run on a single file with a reference transcript::

    python -m msasr.pipeline --audio clip.wav --reference clip.txt --output outputs
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from .asr import TranscribeConfig, transcribe
from .audio import AudioRecord, load_audio_file
from .data import LibriMixSample, discover_librimix, list_sample_pairs
from .evaluate import EvaluationReport
from .llm import LLMClient, PromptStrategy, Refiner, RefineConfig
from .llm.prompts import PromptBuilder
from .preprocess import PreprocessConfig, preprocess

log = logging.getLogger("msasr.pipeline")


def _collect_samples(args) -> list[LibriMixSample]:
    audio_path = Path(args.audio)
    if audio_path.is_file():
        ref = args.reference and Path(args.reference)
        if ref is None:
            log.warning("no --reference given for single-file mode; WER will not be computed")
        return [LibriMixSample(
            id=audio_path.stem,
            mixture_path=audio_path,
            reference_text=ref.read_text(encoding="utf-8").strip() if ref and ref.is_file() else "",
        )]
    if args.librimix:
        samples = list(discover_librimix(audio_path))
    else:
        samples = list_sample_pairs(audio_path)
    if args.limit:
        samples = samples[: args.limit]
    return samples


def run(args) -> int:
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    samples = _collect_samples(args)
    if not samples:
        log.error("no audio samples found under %s", args.audio)
        return 1
    log.info("found %d sample(s)", len(samples))

    asr_cfg = TranscribeConfig(model=args.whisper_model,
                               device=args.device,
                               language=args.language)
    pre_cfg = PreprocessConfig()
    refiner = Refiner(RefineConfig(strategy=PromptStrategy(args.prompt_strategy)))
    report = EvaluationReport()

    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"; transcripts_dir.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    for s in samples:
        sid = s.id
        log.info("[%s] loading + preprocessing %s", sid, s.mixture_path.name)
        record = preprocess(load_audio_file(s.mixture_path, target_sr=16_000), pre_cfg)

        log.info("[%s] transcribing with Whisper (%s)", sid, asr_cfg.model)
        asr_result = transcribe(record, cfg=asr_cfg)
        raw = asr_result.text
        log.info("[%s] raw transcript (%d chars)", sid, len(raw))

        log.info("[%s] refining with LLM", sid)
        refined, backend = refiner.refine(raw)
        log.info("[%s] refined transcript via %s (%d chars)", sid, backend, len(refined))

        (transcripts_dir / f"{sid}_raw.txt").write_text(raw, encoding="utf-8")
        (transcripts_dir / f"{sid}_refined.txt").write_text(refined, encoding="utf-8")

        if s.reference_text:
            report.add(sid, s.reference_text, raw, refined)
        else:
            report.rows.append({"utterance_id": sid, "reference": "", "raw": raw,
                                "refined": refined})

    report.to_csv(out_dir / "report.csv")
    report.to_json(out_dir / "summary.json")
    elapsed = time.perf_counter() - t0
    summary = report.summary()
    log.info("done in %.1fs — summary: %s", elapsed,
             json.dumps({k: round(v, 4) for k, v in summary.items()
                         if isinstance(v, float)}, indent=None))
    log.info("report written to %s and %s", out_dir / "report.csv", out_dir / "summary.json")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="msasr",
                                description="End-to-end multi-speaker ASR using LLMs")
    p.add_argument("--audio", required=True,
                   help="audio file or directory containing (wav, txt) pairs")
    p.add_argument("--reference",
                   help="reference transcript for single-file mode")
    p.add_argument("--output", default="outputs", help="output directory")
    p.add_argument("--config", default=None, help="path to YAML config (optional)")
    p.add_argument("--whisper-model", default="base",
                   help="Whisper model size: tiny|base|small|medium|large-v3")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--language", default="en")
    p.add_argument("--prompt-strategy", default="dialogue",
                   choices=[s.value for s in PromptStrategy])
    p.add_argument("--librimix", action="store_true",
                   help="treat --audio as a LibriMix root directory")
    p.add_argument("--limit", type=int, default=0,
                   help="process at most N samples (0 = all)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.config:
        _apply_yaml_config(args, Path(args.config))
    return run(args)


def _apply_yaml_config(args, path: Path) -> None:
    """Overlay YAML config onto CLI defaults (CLI flags still win)."""
    import yaml
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    asr = cfg.get("asr", {})
    args.whisper_model = args.whisper_model or asr.get("model", "base")
    if asr.get("device"):
        args.device = asr["device"]
    if asr.get("language"):
        args.language = asr["language"]
    llm = cfg.get("llm", {})
    if llm.get("prompt_strategy"):
        args.prompt_strategy = llm["prompt_strategy"]
    ds = cfg.get("dataset", {})
    if ds.get("sample_limit"):
        args.limit = args.limit or ds["sample_limit"]


if __name__ == "__main__":
    sys.exit(main())