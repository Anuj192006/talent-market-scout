"""The single gateway for LLM calls.

Why a wrapper instead of calling ChatGroq directly in each node:
* rate limits are enforced in one place (per-model token bucket + daily request cap);
* malformed structured output is retried with the validation error fed back to the model;
* if the primary model keeps failing, the fallback model takes over;
* real token usage is recorded so the bucket stays accurate.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Sequence, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .budget import BudgetExceeded, DailyCounter, TokenBucket
from .cache import DiskCache
from .config import settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PARSE_ATTEMPTS_PER_MODEL = 2


class LLMError(RuntimeError):
    """Raised only when every model and every retry has failed."""


_buckets: dict[str, TokenBucket] = {}
_counters: dict[str, DailyCounter] = {}
_llm_cache = DiskCache(settings.cache_dir / "llm_cache.sqlite") if settings.llm_cache else None


def _bucket(model: str) -> TokenBucket:
    if model not in _buckets:
        _buckets[model] = TokenBucket(settings.groq_tokens_per_minute)
    return _buckets[model]


def _counter(model: str) -> DailyCounter:
    if model not in _counters:
        _counters[model] = DailyCounter(
            settings.cache_dir / "usage.json", f"groq:{model}", settings.groq_daily_request_cap
        )
    return _counters[model]


@lru_cache(maxsize=None)
def chat_model(model: str, max_tokens: int) -> ChatGroq:
    kwargs = {}
    # Reasoning tokens count against the per-minute budget, so keep them minimal.
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"
    elif model.startswith("qwen/qwen3"):
        kwargs["reasoning_effort"] = "none"
    return ChatGroq(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        max_retries=2,  # the Groq SDK backs off on 429 / 5xx, honouring Retry-After
        timeout=60,
        api_key=settings.groq_api_key or None,
        **kwargs,
    )


def _estimate_tokens(messages: Sequence[BaseMessage], extra: str, max_tokens: int) -> int:
    chars = sum(len(str(m.content)) for m in messages) + len(extra)
    return int(chars / 3.5) + max_tokens


def _spend(model: str, estimate: int) -> None:
    _counter(model).take()
    waited = _bucket(model).acquire(estimate)
    if waited > 1:
        log.info("Waited %.1fs for %s token budget", waited, model)


def _settle(model: str, estimate: int, raw: AIMessage | None) -> None:
    usage = getattr(raw, "usage_metadata", None) or {}
    if usage.get("total_tokens"):
        _bucket(model).adjust(usage["total_tokens"] - estimate)


def _models(preferred: str | None = None, fallbacks: Sequence[str] | None = None) -> list[str]:
    """Models to try in order: the preferred one, the given fallbacks, then primary and fallback."""
    order = [preferred, *(fallbacks or []), settings.primary_model, settings.fallback_model]
    return list(dict.fromkeys(m for m in order if m))


# Groq rejects some outputs server-side (HTTP 400) instead of returning them: a tool call with
# a garbled name, or JSON that fails the schema. These are malformed outputs, not outages, so
# they are retried on the same model with the error shown, like a local parsing error.
_GENERATION_ERRORS = ("failed_generation", "tool_use_failed", "does not match the expected schema",
                      "tool call validation failed")


def _is_generation_error(exc: Exception) -> bool:
    text = str(exc)
    return any(marker in text for marker in _GENERATION_ERRORS)


def _structured_runnable(model: str, max_tokens: int, schema: type[BaseModel]):
    """gpt-oss models support Groq's strict JSON-schema mode: constrained decoding guarantees
    output that matches the schema. Other models use tool calling plus validation and retry."""
    llm = chat_model(model, max_tokens)
    if model.startswith("openai/gpt-oss"):
        return llm.with_structured_output(schema, method="json_schema", strict=True, include_raw=True)
    return llm.with_structured_output(schema, include_raw=True)


def least_loaded(models: Sequence[str]) -> str:
    """The model with the most per-minute token budget left right now (avoids waiting)."""
    def available(m: str) -> float:
        b = _bucket(m)
        with b.lock:
            b._refill()
            return b.tokens
    return max(models, key=available)


def _short_generation_error(exc: Exception) -> str:
    """The validation message from a Groq 400, without the (long) failed generation itself."""
    text = str(exc)
    marker = "'message': "
    if marker in text:
        text = text.split(marker, 1)[1]
    return text.split("'failed_generation'")[0][:400]


def structured(
    schema: type[T],
    messages: list[BaseMessage],
    max_tokens: int = 1500,
    model: str | None = None,
    fallbacks: Sequence[str] | None = None,
) -> T:
    """Call the LLM and return a validated ``schema`` instance (never free text).

    ``model`` picks the first model to try (used to spread parallel batches across models).
    """
    cache_key = None
    if _llm_cache is not None:
        cache_key = DiskCache.make_key(
            "llm", {"schema": schema.__name__, "messages": [m.content for m in messages]}
        )
        hit = _llm_cache.get(cache_key)
        if hit is not None:
            return schema.model_validate(hit)

    schema_text = json.dumps(schema.model_json_schema())
    errors: list[str] = []
    for model in _models(model, fallbacks):
        runnable = _structured_runnable(model, max_tokens, schema)
        convo = list(messages)
        for attempt in range(1, PARSE_ATTEMPTS_PER_MODEL + 1):
            estimate = _estimate_tokens(convo, schema_text, max_tokens)
            try:
                _spend(model, estimate)
                result = runnable.invoke(convo)
            except BudgetExceeded as exc:
                errors.append(f"{model}: {exc}")
                break  # this model is out of daily budget; try the next one
            except Exception as exc:
                if not _is_generation_error(exc):  # a real outage: move to the next model
                    errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
                    log.warning("LLM call failed on %s: %s", model, str(exc)[:300])
                    break
                result = {"parsed": None, "parsing_error": _short_generation_error(exc), "raw": None}
            else:
                _settle(model, estimate, result.get("raw"))
            parsed = result.get("parsed")
            if parsed is not None:
                if cache_key:
                    _llm_cache.set(cache_key, parsed.model_dump())
                return parsed
            # Malformed output: show the model its own error and ask again.
            err = str(result.get("parsing_error"))[:500]
            errors.append(f"{model} attempt {attempt}: invalid output: {err}")
            log.warning("Malformed %s from %s: %s", schema.__name__, model, err)
            convo = convo + [
                HumanMessage(
                    f"Your previous answer did not match the required schema ({err}). "
                    f"Reply again using the {schema.__name__} tool with every required field."
                )
            ]
    raise LLMError("; ".join(errors) or "LLM call failed")


def with_tools(tools: list[BaseTool], messages: list[BaseMessage], max_tokens: int = 800) -> AIMessage:
    """One tool-calling turn: the model sees the tools and decides which calls to make."""
    tool_text = json.dumps([t.args for t in tools])
    errors: list[str] = []
    for model in _models():
        estimate = _estimate_tokens(messages, tool_text, max_tokens)
        try:
            _spend(model, estimate)
            msg = chat_model(model, max_tokens).bind_tools(tools).invoke(messages)
        except BudgetExceeded as exc:
            errors.append(f"{model}: {exc}")
            continue
        except Exception as exc:
            errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
            log.warning("Tool-calling turn failed on %s: %s", model, exc)
            continue
        _settle(model, estimate, msg)
        return msg
    raise LLMError("; ".join(errors) or "LLM call failed")
