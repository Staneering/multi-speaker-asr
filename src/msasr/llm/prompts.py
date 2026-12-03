"""Prompt engineering for LLM-based transcription refinement.

Three prompt strategies are exposed:

* ``dialogue`` – default; produces a structured conversational transcript
  without inventing speaker labels.
* ``generic``  – a flatter grammar / punctuation correction prompt.
* ``minimal``  – bare-bones cleanup, useful for tiny models or smoke runs.

The prompts are kept in plain Python so they can be unit-tested without
instantiating an LLM.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PromptStrategy(str, Enum):
    DIALOGUE = "dialogue"
    GENERIC = "generic"
    MINIMAL = "minimal"


SYSTEM_POLICY = (
    "You are a transcription post-processor. You receive raw text produced by an "
    "automatic speech recognition system from a multi-speaker audio recording. "
    "Your job is to clean up the text so it is readable and faithful to the audio. "
    "You must follow these rules strictly:\n"
    "1. Preserve the original meaning. Do NOT add facts, names, or sentences that "
    "were not spoken.\n"
    "2. Fix obvious ASR artefacts: spelling, punctuation, capitalisation, repeated "
    "words, and missing apostrophes.\n"
    "3. Break long unpunctuated blobs into sentences at plausible turn boundaries.\n"
    "4. Do not invent speaker labels or timestamps.\n"
    "5. Output only the cleaned transcript, no preamble or commentary."
)


DIALOGUE_USER_TEMPLATE = (
    "Below is a raw multi-speaker transcript produced by an ASR system. Multiple "
    "speakers are present and the original speaker boundaries are unknown. "
    "Refine the text so it reads as natural, well-punctuated dialogue while "
    "preserving every spoken word's meaning. Insert paragraph breaks at plausible "
    "turn boundaries but do not invent speaker names.\n\n"
    "RAW TRANSCRIPT:\n"
    "{transcript}\n\n"
    "CLEANED TRANSCRIPT:"
)

GENERIC_USER_TEMPLATE = (
    "Clean up the following ASR transcript. Fix spelling, punctuation and "
    "capitalisation. Preserve the original wording. Do not add or remove "
    "sentences.\n\n"
    "RAW TRANSCRIPT:\n{transcript}\n\n"
    "CLEANED TRANSCRIPT:"
)

MINIMAL_USER_TEMPLATE = (
    "Polish the ASR output below. Keep all words. Add punctuation.\n\n"
    "{transcript}"
)

USER_TEMPLATES = {
    PromptStrategy.DIALOGUE: DIALOGUE_USER_TEMPLATE,
    PromptStrategy.GENERIC: GENERIC_USER_TEMPLATE,
    PromptStrategy.MINIMAL: MINIMAL_USER_TEMPLATE,
}


@dataclass
class PromptBuilder:
    """A small object that builds the system + user prompts for the LLM."""

    strategy: PromptStrategy = PromptStrategy.DIALOGUE
    extra_system: str = ""

    def system_prompt(self) -> str:
        return SYSTEM_POLICY + ("\n\nAdditional instructions:\n" + self.extra_system
                                if self.extra_system else "")

    def user_prompt(self, transcript: str) -> str:
        template = USER_TEMPLATES[self.strategy]
        return template.format(transcript=transcript.strip())


def get_prompt(strategy: PromptStrategy, transcript: str, *,
               extra_system: str = "") -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for *transcript*."""
    builder = PromptBuilder(strategy=strategy, extra_system=extra_system)
    return builder.system_prompt(), builder.user_prompt(transcript)


__all__ = [
    "PromptStrategy",
    "PromptBuilder",
    "SYSTEM_POLICY",
    "USER_TEMPLATES",
    "get_prompt",
]