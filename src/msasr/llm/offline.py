"""Offline, rule-based refiner.

This is a deterministic, dependency-free fallback so the pipeline still
demonstrates end-to-end behaviour without an LLM API key. It does **not**
attempt to be an LLM — it just normalises whitespace, capitalises sentence
starts, adds terminal punctuation, and applies a small set of ASR-typo
fixes. It exists so reviewers can run the project on a laptop, and as a
baseline against which the LLM's contribution can be measured.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


# Common Whisper mis-hearings. Kept short on purpose — overcorrecting hurts
# the WER baseline. Extend conservatively with measured improvements only.
_TYPO_FIXES: dict[str, str] = {
    r"\bgonna\b": "going to",
    r"\bwanna\b": "want to",
    r"\bgotta\b": "have to",
    r"\bkind of\b": "kind of",
    r"\bsort of\b": "sort of",
    r"\bcause\b": "because",
    r"\bcuz\b": "because",
    r"\bcan?t\b": "can't",
    r"\bdon?t\b": "don't",
    r"\bwon?t\b": "won't",
    r"\bI?m\b": "I'm",
    r"\s+": " ",
}


_SENTENCE_SPLIT = re.compile(r"(?<=[\.!?])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[\,\;\:])\s+")


@dataclass
class OfflineRefiner:
    """Apply a small, deterministic set of cleanups to a transcript."""

    max_chars: int = 4096

    def refine(self, transcript: str) -> str:
        if not transcript:
            return ""

        text = transcript.strip()

        # 1. Apply the typo fixes
        for pattern, replacement in _TYPO_FIXES.items():
            if pattern == r"\s+":
                text = re.sub(pattern, " ", text)
            else:
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # 2. Capitalise sentence starts
        pieces: list[str] = []
        for i, sentence in enumerate(_SENTENCE_SPLIT.split(text)):
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence = sentence[0].upper() + sentence[1:]
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            pieces.append(sentence)

        text = " ".join(pieces)

        # 3. Trim any trailing whitespace before returning
        text = text.strip()

        return text[: self.max_chars]