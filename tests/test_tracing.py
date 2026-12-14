"""Langfuse 계측을 네트워크 없이 확인한다. 진짜 Langfuse 대신 받은 기록을 모아 두는 가짜 기록기를 끼운다."""
import contextvars
import threading
from datetime import datetime, timezone

from app import agent, tracing
from app.llm import FakeLLM
from app.main import store


class Obs:
    """관찰 단위 대역. 만든 자식, 받은 값, 닫혔는지를 모아 둔다."""

    def __init__(self, name, as_type="span", **fields):
        self.name, self.as_type, self.fields = name, as_type, dict(fields)
        self.children, self.ended, self.trace_attrs = [], False, {}
        self.trace_id = f"trace-of-{name}"

    def start_observation(self, *, name, as_type="span", **fields):
        child = Obs(name, as_type, **fields)
        self.children.append(child)
        return child

    def update(self, **fields):
        self.fields.update(fields)
        return self

    def end(self, **kwargs):
        self.ended = True

    def set_trace(self, tags=None, metadata=None):
        self.trace_attrs.setdefault("tags", []).extend(tags or [])
        self.trace_attrs.setdefault("metadata", {}).update(metadata or {})
        return self


def record(monkeypatch):
    traces = []

    def start_trace(name, as_type="span", **fields):
        traces.append(Obs(name, as_type, **fields))
        return traces[-1]

    monkeypatch.setattr(tracing, "start_trace", start_trace)
    return traces


def test_keys_missing_turns_tracing_off():
    assert tracing.setup() is None
    assert tracing.start_trace("chat-turn") is tracing.NOTHING
    tracing.flush()  # 꺼져 있으면 아무것도 하지 않는다


def test_mask_hides_phone_email_card_only():
    data = {"input": "번호 010-1234-5678, 01098765432, 메일 a.b@example.com, 카드 1234 5678 9012 3456",
            "n": 3, "list": ["02-123-4567"]}
    text = str(tracing.mask(data=data))
    for secret in ("010-1234-5678", "01098765432", "example.com", "9012", "123-4567"):
        assert secret not in text
    assert tracing.mask(data=data)["n"] == 3
    plain = "12월 11일(금) 09:00 회의, 2026-12-11T09:00:00+09:00, 기온 3도"
    assert tracing.mask(data=plain) == plain


def test_chat_turn_records_observations_in_order(monkeypatch):
    traces = record(monkeypatch)
    events = list(agent.run_turn("내일 서울 날씨 어때?", "trace-user", FakeLLM(delay=0), store, False))
    assert events[-1]["type"] == "done"

    (turn,) = traces
    assert turn.name == "chat-turn" and turn.ended
    assert [c.name for c in turn.children] == ["safety", "choose-tools", "tool:get_weather", "reply", "memory-update"]
    assert all(c.ended for c in turn.children)
    kinds = {c.name: c.as_type for c in turn.children}
    assert kinds["choose-tools"] == kinds["reply"] == kinds["memory-update"] == "generation"

    choose = turn.children[1]
    assert choose.fields["model"] == "fake"
    assert choose.fields["metadata"]["tools"] == ["get_weather"]
    assert choose.fields["metadata"]["decided_by"] == "rule"
    assert "ok" in turn.children[2].fields["metadata"]
    reply = turn.children[3]
    assert reply.fields["completion_start_time"] is not None
    assert reply.fields["output"] == turn.fields["output"]
    assert turn.fields["user_id"] == "trace-user"
    assert turn.trace_attrs["tags"] == ["get_weather"]
    assert turn.trace_attrs["metadata"]["tools"] == "get_weather"
    assert turn.trace_attrs["metadata"]["safety"] is False


def test_crisis_turn_stops_after_safety(monkeypatch):
    traces = record(monkeypatch)
    list(agent.run_turn("요즘 너무 죽고 싶어", "trace-user", FakeLLM(delay=0), store, False))
    (turn,) = traces
    assert [c.name for c in turn.children] == ["safety"]
    assert turn.children[0].fields["output"] == {"crisis": True} and turn.ended
    assert turn.trace_attrs["tags"] == ["안전 응답"] and turn.trace_attrs["metadata"]["safety"] is True


def test_traced_llm_records_tokens_and_errors():
    class CountingLLM:
        model = "test-model"

        def complete_text(self, messages, usage=None):
            usage.update(input=12, output=3)
            return "답"

        def complete_json(self, system, user, usage=None):
            raise ValueError("형식 오류")

    parent = Obs("chat-turn")
    llm = tracing.TracedLLM(CountingLLM(), parent, "memory-summary")
    assert llm.complete_text([{"role": "user", "content": "안녕"}]) == "답"
    (gen,) = parent.children
    assert gen.name == "memory-summary" and gen.as_type == "generation" and gen.ended
    assert gen.fields["model"] == "test-model"
    assert gen.fields["usage_details"] == {"input": 12, "output": 3}

    try:
        llm.complete_json("시스템", "사용자")
    except ValueError:
        pass
    assert parent.children[1].fields["level"] == "ERROR" and parent.children[1].ended


def test_greeting_is_one_generation_trace(monkeypatch):
    traces = record(monkeypatch)
    assert agent.greet("trace-greeting-user", FakeLLM(delay=0), store) is not None
    (greeting,) = traces
    assert greeting.name == "greeting" and greeting.as_type == "generation" and greeting.ended
    assert greeting.fields["model"] == "fake" and greeting.fields["output"]


def test_session_id_uses_korean_date():
    late_utc = datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc)  # 한국 시각 12월 12일 05시
    assert tracing.session_id("u1", late_utc) == "u1-2026-12-12"


def test_trace_attributes_reach_every_observation_across_threads(monkeypatch):
    """진짜 Langfuse 클라이언트로 기록하되 메모리에만 모은다. 스트리밍처럼 한 턴의 조각마다 다른 스레드에서 실행해도
    모든 관찰 단위에 user, session, version, environment 가 붙고, 도구를 고른 뒤의 단위에는 태그가 붙어야 한다."""
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = Langfuse(public_key="pk-lf-test-propagation", secret_key="sk-lf-test-propagation",
                      base_url="http://127.0.0.1:9", environment="test",
                      should_export_span=is_langfuse_span, span_exporter=exporter)
    monkeypatch.setattr(tracing, "_client", client)

    turn = agent.run_turn("내일 서울 날씨 어때?", "attr-user", FakeLLM(delay=0), store, False)

    def step():  # Starlette 처럼 조각마다 새 스레드 + 복사한 흐름(context)에서 실행한다
        box = {}
        context = contextvars.copy_context()
        worker = threading.Thread(target=lambda: box.update(event=context.run(next, turn, None)))
        worker.start()
        worker.join()
        return box["event"]

    while step() is not None:
        pass
    client.flush()

    spans = {span.name: dict(span.attributes) for span in exporter.get_finished_spans()}
    assert set(spans) >= {"chat-turn", "safety", "choose-tools", "tool:get_weather", "reply", "memory-update"}
    for name, attrs in spans.items():
        assert attrs["user.id"] == "attr-user", name
        assert attrs["session.id"] == tracing.session_id("attr-user"), name
        assert attrs["langfuse.version"] == "local", name
        assert attrs["langfuse.environment"] == "test", name
        assert attrs["langfuse.trace.metadata.commit"] == '"local"' or attrs["langfuse.trace.metadata.commit"] == "local", name
    for name in ("tool:get_weather", "reply", "memory-update"):
        assert "get_weather" in spans[name]["langfuse.trace.tags"], name
