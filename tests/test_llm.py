"""Tests for the offline refiner and the LLM client (mocked)."""
from msasr.llm import LLMClient, LLMConfig, LLMResponse, OfflineRefiner, Refiner
from msasr.llm.client import LLMError
from msasr.llm.prompts import PromptStrategy


# --- offline refiner --------------------------------------------------------

def test_offline_capitalises_sentence_starts():
    out = OfflineRefiner().refine("hello world. another sentence here")
    assert out.startswith("Hello")


def test_offline_adds_terminal_punctuation():
    out = OfflineRefiner().refine("hello world")
    assert out.endswith(".")


def test_offline_handles_empty_input():
    assert OfflineRefiner().refine("") == ""


def test_offline_collapses_whitespace():
    out = OfflineRefiner().refine("hello   world")
    assert "  " not in out


# --- online client (mocked) -------------------------------------------------

def test_client_requires_api_key():
    c = LLMClient(LLMConfig(api_key=""))
    assert not c.is_configured
    with __import__("pytest").raises(LLMError):
        c.refine("sys", "user")


def test_refiner_prefers_offline_when_no_key():
    r = Refiner(config=None, client=LLMClient(LLMConfig(api_key="")))
    text, backend = r.refine("hello world")
    assert backend == "offline"
    assert "Hello" in text


def test_refiner_falls_back_online_to_offline(monkeypatch):
    # Pretend we DO have a key
    client = LLMClient(LLMConfig(api_key="test"))
    # but make the call fail so the offline refiner is used
    monkeypatch.setattr(client, "refine",
                        lambda *_a, **_kw: (_ for _ in ()).throw(LLMError("boom")))
    r = Refiner(client=client)
    text, backend = r.refine("hello world")
    assert backend == "offline"
    assert text


def test_refiner_uses_online_when_configured(monkeypatch):
    client = LLMClient(LLMConfig(api_key="test"))
    monkeypatch.setattr(client, "refine",
                        lambda sys_p, usr_p: LLMResponse(
                            text="REFINED OUTPUT", model="test-model"))
    r = Refiner(client=client)
    text, backend = r.refine("hello world")
    assert backend.startswith("online:")
    assert text == "REFINED OUTPUT"