"""Langfuse 계측을 네트워크 없이 확인한다. 진짜 Langfuse 대신 받은 기록을 모아 두는 가짜 기록기를 끼운다."""
from app import agent, tracing
from app.llm import FakeLLM
from app.main import store


class Obs:
    """관찰 단위 대역. 만든 자식, 받은 값, 닫혔는지를 모아 둔다."""

    def __init__(self, name, as_type="span", **fields):
        self.name, self.as_type, self.fields = name, as_type, dict(fields)
        self.children, self.ended = [], False

    def start_observation(self, *, name, as_type="span", **fields):
        child = Obs(name, as_type, **fields)
        self.children.append(child)
        return child

    def update(self, **fields):
        self.fields.update(fields)
        return self

    def end(self, **kwargs):
        self.ended = True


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


def test_crisis_turn_stops_after_safety(monkeypatch):
    traces = record(monkeypatch)
    list(agent.run_turn("요즘 너무 죽고 싶어", "trace-user", FakeLLM(delay=0), store, False))
    (turn,) = traces
    assert [c.name for c in turn.children] == ["safety"]
    assert turn.children[0].fields["output"] == {"crisis": True} and turn.ended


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
