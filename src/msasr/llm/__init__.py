"""LLM refinement layer.

Submodules
----------

* ``prompts``  – prompt templates
* ``client``   – OpenAI-compatible client (works with local servers too)
* ``offline``  – rule-based refiner used when no API key is available

The LLM **never** sees raw audio. It operates only on Whisper's text
output and is constrained by a prompt that forbids content invention.
"""

from .client import LLMClient, LLMConfig, LLMResponse
from .offline import OfflineRefiner
from .prompts import PromptBuilder, PromptStrategy, get_prompt
from .refiner import RefineConfig, Refiner

__all__ = [
    "LLMClient",
    "LLMConfig",
    "LLMResponse",
    "OfflineRefiner",
    "PromptBuilder",
    "PromptStrategy",
    "get_prompt",
    "Refiner",
    "RefineConfig",
]