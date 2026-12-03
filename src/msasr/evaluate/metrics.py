"""Word Error Rate, Character Error Rate and report aggregation."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

log = logging.getLogger(__name__)


@dataclass
class WERResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_length: int

    @classmethod
    def from_jiwer(cls, measure) -> "WERResult":
        return cls(
            wer=float(measure.wer),
            substitutions=int(getattr(measure, "substitutions", 0)),
            deletions=int(getattr(measure, "deletions", 0)),
            insertions=int(getattr(measure, "insertions", 0)),
            hits=int(getattr(measure, "hits", 0)),
            reference_length=int(getattr(measure, "hits", 0))
            + int(getattr(measure, "substitutions", 0))
            + int(getattr(measure, "deletions", 0)),
        )


@dataclass
class CERResult:
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_length: int

    @classmethod
    def from_jiwer(cls, measure) -> "CERResult":
        return cls(
            cer=float(measure.cer),
            substitutions=int(getattr(measure, "substitutions", 0)),
            deletions=int(getattr(measure, "deletions", 0)),
            insertions=int(getattr(measure, "insertions", 0)),
            hits=int(getattr(measure, "hits", 0)),
            reference_length=int(getattr(measure, "hits", 0))
            + int(getattr(measure, "substitutions", 0))
            + int(getattr(measure, "deletions", 0)),
        )


@dataclass
class EvaluationReport:
    rows: list[dict] = field(default_factory=list)

    # ---- row-level ---------------------------------------------------------

    def add(self,
            utterance_id: str,
            reference: str,
            raw: str,
            refined: str) -> None:
        from jiwer import process_characters, process_words

        ref_n = normalise_text(reference)
        raw_n = normalise_text(raw)
        refined_n = normalise_text(refined)

        wer_raw = WERResult.from_jiwer(process_words(ref_n, raw_n))
        wer_refined = WERResult.from_jiwer(process_words(ref_n, refined_n))
        cer_raw = CERResult.from_jiwer(process_characters(ref_n, raw_n))
        cer_refined = CERResult.from_jiwer(process_characters(ref_n, refined_n))

        # Raw-vs-refined alignment: treats refined as the pseudo-reference,
        # so this measures how much the LLM changed the Whisper output,
        # independent of any ground-truth transcript.
        wer_rr = WERResult.from_jiwer(process_words(raw_n, refined_n))
        cer_rr = CERResult.from_jiwer(process_characters(raw_n, refined_n))

        self.rows.append({
            "utterance_id": utterance_id,
            "reference": reference,
            "raw": raw,
            "refined": refined,
            "wer_raw": wer_raw.wer,
            "wer_refined": wer_refined.wer,
            "wer_delta": wer_refined.wer - wer_raw.wer,
            "cer_raw": cer_raw.cer,
            "cer_refined": cer_refined.cer,
            "cer_delta": cer_refined.cer - cer_raw.cer,
            "wer_raw_vs_refined": wer_rr.wer,
            "cer_raw_vs_refined": cer_rr.cer,
            "wer_raw_substitutions": wer_raw.substitutions,
            "wer_raw_deletions": wer_raw.deletions,
            "wer_raw_insertions": wer_raw.insertions,
            "wer_refined_substitutions": wer_refined.substitutions,
            "wer_refined_deletions": wer_refined.deletions,
            "wer_refined_insertions": wer_refined.insertions,
            "wer_rr_substitutions": wer_rr.substitutions,
            "wer_rr_deletions": wer_rr.deletions,
            "wer_rr_insertions": wer_rr.insertions,
        })

    # ---- aggregation -------------------------------------------------------

    def summary(self) -> dict:
        if not self.rows:
            return {}
        keys = ("wer_raw", "wer_refined", "cer_raw", "cer_refined",
                "wer_delta", "cer_delta", "wer_raw_vs_refined",
                "cer_raw_vs_refined")
        out: dict[str, float] = {}
        n = len(self.rows)
        for k in keys:
            out[f"mean_{k}"] = sum(r[k] for r in self.rows) / n
            out[f"min_{k}"] = min(r[k] for r in self.rows)
            out[f"max_{k}"] = max(r[k] for r in self.rows)
        out["count"] = n
        # WER reduction (positive number = improvement)
        raw = sum(r["wer_raw"] for r in self.rows) / n
        refined = sum(r["wer_refined"] for r in self.rows) / n
        out["wer_relative_reduction"] = (raw - refined) / raw if raw > 0 else 0.0
        return out

    # ---- I/O ---------------------------------------------------------------

    def to_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        import csv
        if not self.rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"rows": self.rows, "summary": self.summary()},
                                   indent=2, ensure_ascii=False),
                        encoding="utf-8")


def normalise_text(text: str, *, lowercase: bool = True) -> str:
    """Light normaliser used before computing WER/CER."""
    if text is None:
        return ""
    out = text.strip()
    if lowercase:
        out = out.lower()
    return " ".join(out.split())


def evaluate_pair(reference: str, raw: str, refined: str, *, utterance_id: str = "") -> dict:
    """Evaluate a single (reference, raw, refined) triple."""
    report = EvaluationReport()
    report.add(utterance_id, reference, raw, refined)
    return report.rows[0]