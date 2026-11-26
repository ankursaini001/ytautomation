from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from ytagent.llm import ClaudeLLM, LLMRefusal, ScriptedLLM, estimate_cost, strict_schema


class Inner(BaseModel):
    label: str = Field(max_length=10)


class Out(BaseModel):
    name: str
    score: float = Field(ge=0, le=1)
    items: list[Inner]
    note: str | None = None


def test_strict_schema_closes_objects_and_strips_constraints():
    s = strict_schema(Out)
    assert s["additionalProperties"] is False
    assert set(s["required"]) == {"name", "score", "items", "note"}
    inner = s["$defs"]["Inner"]
    assert inner["additionalProperties"] is False and "maxLength" not in inner["properties"]["label"]
    assert "minimum" not in s["properties"]["score"]


def test_estimate_cost_opus():
    assert estimate_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert estimate_cost("claude-opus-5-5", 0, 1_000_000) == pytest.approx(20.0)


class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


def _msg(text, stop="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, model="claude-opus-5-5", stop_details=SimpleNamespace(category="cyber", explanation="x"),
        usage=SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


def _client(msgs, seen):
    def stream(**kw):
        seen.append(kw)
        return _FakeStream(msgs.pop(0))

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))


def test_claude_structured_retries_then_parses():
    seen, usages = [], []
    good = '{"name":"a","score":0.5,"items":[{"label":"x"}],"note":null}'
    llm = ClaudeLLM(model="claude-opus-5-5", effort="high", server_fallbacks=True,
                    usage_sink=usages.append, client=_client([_msg("not json"), _msg(good)], seen))
    out = llm.structured("sys", "prompt", Out, purpose="t")
    assert out.name == "a" and len(seen) == 2 and len(usages) == 2
    kw = seen[0]
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"]["effort"] == "high" and kw["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in kw  # Opus 5.5: thinking is always on; never send disabled/budget_tokens


def test_claude_refusal_raises():
    llm = ClaudeLLM(model="claude-opus-5-5", effort="high", server_fallbacks=False,
                    client=_client([_msg("", stop="refusal")], []))
    with pytest.raises(LLMRefusal):
        llm.complete("s", "p")


def test_scripted_llm():
    llm = ScriptedLLM({"t": {"name": "b", "score": 1, "items": []}})
    assert llm.structured("s", "p", Out, purpose="t").name == "b"
    assert llm.calls[0]["purpose"] == "t"
