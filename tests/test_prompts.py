"""Tests for the prompt engineering module."""
import pytest

from msasr.llm.prompts import (SYSTEM_POLICY, PromptBuilder, PromptStrategy,
                               get_prompt)


def test_all_strategies_contain_transcript():
    for strategy in PromptStrategy:
        sys_p, user_p = get_prompt(strategy, "hello world")
        assert "hello world" in user_p
        assert sys_p == SYSTEM_POLICY or sys_p.startswith("You are a transcription")


def test_dialogue_prompt_mentions_multi_speaker():
    _, user_p = get_prompt(PromptStrategy.DIALOGUE, "x")
    assert "multi-speaker" in user_p


def test_extra_system_is_appended():
    builder = PromptBuilder(extra_system="Keep UK spelling.")
    assert "Keep UK spelling." in builder.system_prompt()
    assert builder.system_prompt().startswith(SYSTEM_POLICY)


def test_strategies_differ():
    assert (PromptBuilder(strategy=PromptStrategy.DIALOGUE).user_prompt("t")
            != PromptBuilder(strategy=PromptStrategy.MINIMAL).user_prompt("t"))


def test_strategy_from_string():
    assert PromptStrategy("dialogue") is PromptStrategy.DIALOGUE