"""Thin Claude API wrapper used by every module.

* Structured output via ``output_config.format`` (JSON schema from a Pydantic model), validated with Pydantic.
* Server-side refusal fallback (beta) on by default, so a policy decline is retried on a fallback model.
* Streaming + ``get_final_message()`` so long scripts never hit HTTP timeouts.
* Every call reports token usage and cost to a sink, which feeds net revenue (payouts minus API cost).

Modules accept any object satisfying ``LLM`` so tests and dry runs can pass ``ScriptedLLM``.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens: (input, output). Cache reads ~0.1x input, cache writes ~1.25x input.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    def __init__(self, category: str | None, explanation: str | None):
        self.category, self.explanation = category, explanation
        super().__init__(f"model declined (category={category}): {explanation}")


class LLMTruncated(LLMError):
    pass


@dataclass
class Usage:
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    request_id: str | None
    purpose: str


UsageSink = Callable[[Usage], None]


class LLM(Protocol):
    def complete(self, system: str, prompt: str, *, purpose: str = "", effort: str | None = None,
                 max_tokens: int = 16000) -> str: ...

    def structured(self, system: str, prompt: str, schema: type[T], *, purpose: str = "",
                   effort: str | None = None, max_tokens: int = 16000) -> T: ...


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    base = next((p for m, p in PRICES_PER_MTOK.items() if model.startswith(m)), PRICES_PER_MTOK["claude-opus-5-5"])
    inp, out = base
    return (input_tokens * inp + cache_read * inp * 0.1 + cache_write * inp * 1.25 + output_tokens * out) / 1_000_000


# ---------------------------------------------------------------- JSON schema for structured outputs
_UNSUPPORTED_KEYS = {
    "title", "default", "examples", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "minLength", "maxLength", "maxItems", "pattern", "uniqueItems",
}
# Keywords whose value maps names to sub-schemas, holds one sub-schema, or a list of sub-schemas.
_SCHEMA_MAPS = {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
_SCHEMA_VALUED = {"items", "additionalItems", "contains", "not", "if", "then", "else", "propertyNames",
                  "unevaluatedItems", "unevaluatedProperties"}
_SCHEMA_LISTS = {"anyOf", "allOf", "oneOf", "prefixItems"}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> structured-outputs schema: closed objects, all properties required,
    unsupported constraint keywords stripped (Pydantic still enforces them on the parsed result)."""
    schema = copy.deepcopy(model.model_json_schema())

    def walk(node: Any) -> Any:
        """Rewrite one *schema* node. Name->schema mappings (properties, $defs) are walked value by value, so a
        field that happens to be called ``title``, ``default`` or ``pattern`` is never mistaken for a keyword."""
        if isinstance(node, list):
            for v in node:
                walk(v)
            return node
        if not isinstance(node, dict):
            return node
        for k in list(node):
            if k in _UNSUPPORTED_KEYS:
                node.pop(k)
        if isinstance(node.get("minItems"), int) and node["minItems"] > 1:
            node.pop("minItems")
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}).keys())
        for k, v in node.items():
            if k in _SCHEMA_MAPS and isinstance(v, dict):
                for sub in v.values():
                    walk(sub)
            elif k in _SCHEMA_VALUED or k in _SCHEMA_LISTS:
                walk(v)
            # every other keyword (enum, const, required, type, description ...) holds data, not schemas
        return node

    return walk(schema)


# ---------------------------------------------------------------- Claude client
class ClaudeLLM:
    def __init__(
        self,
        model: str | None = None,
        effort: str | None = None,
        server_fallbacks: bool | None = None,
        usage_sink: UsageSink | None = None,
        client: Any = None,
    ):
        from ytagent.config import get_settings

        s = get_settings()
        self.model = model or s.llm_model
        self.effort = effort or s.llm_effort
        self.server_fallbacks = s.llm_server_fallbacks if server_fallbacks is None else server_fallbacks
        self.usage_sink = usage_sink
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client

    # -- public API
    def complete(self, system: str, prompt: str, *, purpose: str = "", effort: str | None = None,
                 max_tokens: int = 16000) -> str:
        msg = self._call(system, prompt, purpose=purpose, effort=effort, max_tokens=max_tokens)
        return _text_of(msg)

    def structured(self, system: str, prompt: str, schema: type[T], *, purpose: str = "",
                   effort: str | None = None, max_tokens: int = 16000) -> T:
        fmt = {"type": "json_schema", "schema": strict_schema(schema)}
        last_err: Exception | None = None
        for attempt in range(2):
            p = prompt if attempt == 0 else (
                f"{prompt}\n\nYour previous answer failed validation: {last_err}. Return corrected JSON."
            )
            msg = self._call(system, p, purpose=purpose, effort=effort, max_tokens=max_tokens, output_format=fmt)
            try:
                return schema.model_validate(json.loads(_text_of(msg)))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                log.warning("structured output failed validation (%s), attempt %d", purpose, attempt + 1)
        raise LLMError(f"structured output for {purpose or schema.__name__} failed validation: {last_err}")

    # -- internals
    def _call(self, system: str, prompt: str, *, purpose: str, effort: str | None, max_tokens: int,
              output_format: dict | None = None):
        output_config: dict[str, Any] = {"effort": effort or self.effort}
        if output_format:
            output_config["format"] = output_format
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        if self.server_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        with self._client.beta.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        self._report(msg, purpose)
        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            raise LLMRefusal(getattr(details, "category", None), getattr(details, "explanation", None))
        if msg.stop_reason == "max_tokens":
            raise LLMTruncated(f"{purpose}: hit max_tokens={max_tokens}")
        return msg

    def _report(self, msg: Any, purpose: str) -> None:
        u = msg.usage
        cr = getattr(u, "cache_read_input_tokens", 0) or 0
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0
        usage = Usage(
            model=msg.model,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=cr,
            cache_write_tokens=cw,
            cost_usd=estimate_cost(msg.model, u.input_tokens, u.output_tokens, cr, cw),
            request_id=getattr(msg, "_request_id", None),
            purpose=purpose,
        )
        log.debug("llm usage %s", usage)
        if self.usage_sink:
            try:
                self.usage_sink(usage)
            except Exception:  # cost tracking must never break production, but a lost cost must be visible
                log.exception("usage sink failed; LLM cost NOT recorded: $%.6f %s (%s, request %s)",
                              usage.cost_usd, usage.model, purpose, usage.request_id)


def _text_of(msg: Any) -> str:
    parts = [b.text for b in msg.content if getattr(b, "type", None) == "text"]
    if not parts:
        raise LLMError("response contained no text block")
    return "".join(parts)


_usage_session: ContextVar[Any] = ContextVar("ytagent_llm_usage_session", default=None)


@contextmanager
def bind_usage_session(session: Any) -> Iterator[None]:
    """Within the block, :func:`db_usage_sink` writes cost rows into ``session`` (the caller's transaction).

    Use it whenever LLM calls happen inside an open session that has already written (e.g. quota rows): on SQLite
    a second connection would block on that transaction's write lock and the cost row would be lost. The rows are
    tracked with :func:`ytagent.db.usage.add_usage_row`, so they also survive a rollback of the surrounding work
    when the caller uses :func:`~ytagent.db.usage.rollback_preserving_usage` (``session_scope`` does).
    """
    token = _usage_session.set(session)
    try:
        yield
    finally:
        _usage_session.reset(token)


def db_usage_sink(channel_id: int | None = None, session: Any = None) -> UsageSink:
    """Write each call's cost to ``cost_entries`` (category=llm).

    Target, in order: ``session`` if given, the session bound with :func:`bind_usage_session`, else a short
    transaction of its own (fine when no other transaction holds the database's write lock).
    """

    def sink(u: Usage) -> None:
        from ytagent.db import session_scope
        from ytagent.db.models import CostCategory, CostEntry
        from ytagent.db.usage import add_usage_row

        entry = CostEntry(
            day=date.today(), channel_id=channel_id, category=CostCategory.LLM, amount_usd=round(u.cost_usd, 6),
            description=f"{u.model} {u.purpose} in={u.input_tokens} out={u.output_tokens}", ref=u.request_id,
        )
        target = session if session is not None else _usage_session.get()
        if target is not None:
            add_usage_row(target, entry)
            return
        with session_scope() as s:
            s.add(entry)

    return sink


# ---------------------------------------------------------------- test / dry-run double
class ScriptedLLM:
    """Deterministic stand-in. ``responses`` maps a purpose (or "*") to a string, dict, model or callable."""

    def __init__(self, responses: dict[str, Any] | None = None):
        self.responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def _get(self, purpose: str, system: str, prompt: str) -> Any:
        self.calls.append({"purpose": purpose, "system": system, "prompt": prompt})
        r = self.responses.get(purpose, self.responses.get("*"))
        if r is None:
            raise LLMError(f"ScriptedLLM has no response for purpose {purpose!r}")
        return r(system, prompt) if callable(r) else r

    def complete(self, system: str, prompt: str, *, purpose: str = "", effort: str | None = None,
                 max_tokens: int = 16000) -> str:
        r = self._get(purpose, system, prompt)
        return r if isinstance(r, str) else json.dumps(r.model_dump() if isinstance(r, BaseModel) else r)

    def structured(self, system: str, prompt: str, schema: type[T], *, purpose: str = "",
                   effort: str | None = None, max_tokens: int = 16000) -> T:
        r = self._get(purpose, system, prompt)
        if isinstance(r, schema):
            return r
        if isinstance(r, str):
            r = json.loads(r)
        return schema.model_validate(r)
