"""The LLM gateway: retries malformed output on the same model, then falls back."""

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from scout import llm


class Answer(BaseModel):
    value: int


class FakeRunnable:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = 0

    def invoke(self, messages):
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def install(monkeypatch, per_model):
    monkeypatch.setattr(llm, "_structured_runnable", lambda model, max_tokens, schema: per_model[model])
    monkeypatch.setattr(llm, "_spend", lambda model, estimate: None)


def test_groq_generation_error_is_retried_on_the_same_model(monkeypatch):
    primary = FakeRunnable([
        Exception("Error code: 400 - {'error': {'message': 'tool call validation failed', 'failed_generation': '...'}}"),
        {"parsed": Answer(value=7), "parsing_error": None, "raw": None},
    ])
    install(monkeypatch, {llm.settings.primary_model: primary, llm.settings.fallback_model: FakeRunnable([])})
    assert llm.structured(Answer, [HumanMessage("x")]).value == 7
    assert primary.calls == 2


def test_outage_moves_to_the_fallback_model(monkeypatch):
    fallback = FakeRunnable([{"parsed": Answer(value=1), "parsing_error": None, "raw": None}])
    install(monkeypatch, {llm.settings.primary_model: FakeRunnable([ConnectionError("down")]),
                          llm.settings.fallback_model: fallback})
    assert llm.structured(Answer, [HumanMessage("x")]).value == 1


def test_all_models_failing_raises_llm_error(monkeypatch):
    bad = {"parsed": None, "parsing_error": "missing field", "raw": None}
    install(monkeypatch, {llm.settings.primary_model: FakeRunnable([bad]),
                          llm.settings.fallback_model: FakeRunnable([bad])})
    with pytest.raises(llm.LLMError):
        llm.structured(Answer, [HumanMessage("x")])
