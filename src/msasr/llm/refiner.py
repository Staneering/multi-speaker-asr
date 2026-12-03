"""Convenience facade for the LLM refinement stage.

Picks the right backend (offline vs. online) and exposes a single
:mim:`refine` method used by the orchestrator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .client import LLMClient, LLMError
from .offline import OfflineRefiner
from .prompts import PromptStrategy, get_prompt

log = logging.getLogger(__name__)


@dataclass
class RefineConfig:
    strategy: PromptStrategy = PromptStrategy.DIALOGUE
    prefer: str = "auto"          # auto | online | offline
    extra_system: str = ""


class Refiner:
    """High-level refiner that picks a backend and applies a prompt strategy."""

    def __init__(self,
                 config: Optional[RefineConfig] = None,
                 *,
                 client: Optional[LLMClient] = None,
                 offline: Optional[OfflineRefiner] = None) -> None:
        self.config = config or RefineConfig()
        self.client = client or LLMClient()
        self.offline = offline or OfflineRefiner()

    def _use_online(self) -> bool:
        if self.config.prefer == "online":
            return self.client.is_configured
        if self.config.prefer == "offline":
            return False
        # auto: prefer online if a key is set, otherwise offline
        return self.client.is_configured

    def refine(self, transcript: str) -> tuple[str, str]:
        """Return ``(refined_text, backend_name)``."""
        system_prompt, user_prompt = get_prompt(self.config.strategy,
                                               transcript,
                                               extra_system=self.config.extra_system)
        if self._use_online():
            try:
                resp = self.client.refine(system_prompt, user_prompt)
                return resp.text, f"online:{self.client.config.model}"
            except LLMError as exc:
                log.warning("online LLM failed (%s) — falling back to offline", exc)

        return self.offline.refine(transcript), "offline"


__all__ = ["Refiner", "RefineConfig"]