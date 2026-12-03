"""OpenAI-compatible LLM client.

The client is intentionally generic — it speaks the OpenAI Chat
Completions protocol so it works with:

* OpenAI's hosted API,
* local OpenAI-compatible servers (LM Studio, llama.cpp ``server``,
  vLLM, Ollama, etc.).

If the API call fails for any reason, the caller can decide whether to
fall back to :class:`~msasr.llm.offline.OfflineRefiner`.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_output_tokens: int = 2048
    timeout: int = 60
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"


@dataclass
class LLMResponse:
    text: str
    model: str
    raw: Optional[dict] = None
    usage: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    """Raised when the LLM backend cannot complete a request."""


class LLMClient:
    """Thin wrapper over the OpenAI Python SDK.

    The SDK is imported lazily so the project still imports cleanly on
    machines that haven't installed it.
    """

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or self._from_env()
        self._client = None

    # ------------------------------------------------------------------ env

    @staticmethod
    def _from_env() -> LLMConfig:
        # Pull from a .env file if one is present (no-op if python-dotenv missing)
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        return LLMConfig(
            provider=os.getenv("LLM_PROVIDER", "openai"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048")),
            timeout=int(os.getenv("LLM_TIMEOUT", "60")),
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.config.api_key)

    # -------------------------------------------------------------- internal

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise LLMError(
                "The 'openai' package is not installed. "
                "Install with `pip install openai` or use OfflineRefiner."
            ) from exc

        self._client = OpenAI(
            api_key=self.config.api_key or "sk-no-key",
            base_url=self.config.base_url,
            timeout=self.config.timeout,
        )
        return self._client

    # ------------------------------------------------------------------ API

    def refine(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a single chat completion request and return the response."""
        if not self.is_configured:
            raise LLMError("LLM_API_KEY is not set; cannot use the online client.")

        client = self._ensure_client()
        try:
            resp = client.chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_output_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as exc:
            raise LLMError(f"LLM backend error: {exc}") from exc

        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        usage = {}
        if getattr(resp, "usage", None):
            usage = dict(resp.usage.model_dump() if hasattr(resp.usage, "model_dump")
                         else resp.usage)
        return LLMResponse(text=text, model=resp.model, raw=resp.model_dump()
                           if hasattr(resp, "model_dump") else None,
                           usage=usage)