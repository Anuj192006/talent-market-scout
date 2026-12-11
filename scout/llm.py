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
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"  # reasoning tokens count against the per-minute budget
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


def _models() -> list[str]:
    models = [settings.primary_model]
    if settings.fallback_model and settings.fallback_model != settings.primary_model:
        models.append(settings.fallback_model)
    return models


def structured(schema: type[T], messages: list[BaseMessage], max_tokens: int = 1500) -> T:
    """Call the LLM and return a validated ``schema`` instance (never free text)."""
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
    for model in _models():
        runnable = chat_model(model, max_tokens).with_structured_output(schema, include_raw=True)
        convo = list(messages)
        for attempt in range(1, PARSE_ATTEMPTS_PER_MODEL + 1):
            estimate = _estimate_tokens(convo, schema_text, max_tokens)
            try:
                _spend(model, estimate)
                result = runnable.invoke(convo)
            except BudgetExceeded as exc:
                errors.append(f"{model}: {exc}")
                break  # this model is out of daily budget; try the next one
            except Exception as exc:  # API error after the SDK's own retries
                errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
                log.warning("LLM call failed on %s: %s", model, exc)
                break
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
