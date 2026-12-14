"""좋아요, 별로예요, 신고를 Langfuse 점수로 보내는 길을 네트워크 없이 확인한다."""
import json

from fastapi.testclient import TestClient

from app import tracing
from app.main import app, store

client = TestClient(app)
ME = "local-user"  # AUTH=none 일 때 서버가 쓰는 사용자


class Scores:
    """Langfuse 클라이언트 대신 끼우는 가짜. 받은 점수와 flush 를 부른 순서를 모아 둔다."""

    def __init__(self):
        self.calls = []

    def create_score(self, **fields):
        self.calls.append(("score", fields))

    def flush(self):
        self.calls.append(("flush", {}))


def use_fake_client(monkeypatch):
    scores = Scores()
    monkeypatch.setattr(tracing, "_client", scores)
    return scores


def reply_with_trace(trace_id="a" * 32, uid=ME):
    return store.add_message(uid, "assistant", "답", {"trace_id": trace_id})


def test_feedback_without_langfuse_keys_is_skipped_without_error():
    """키가 없으면(테스트 기본) 점수는 건너뛰고 200 을 돌려준다."""
    r = client.post("/api/chat", json={"message": "안녕"})
    done = next(e for e in map(json.loads, r.text.splitlines()) if e["type"] == "done")
    r = client.post("/api/feedback", json={"message_id": done["message_id"], "liked": True})
    assert r.status_code == 200 and r.json() == {"ok": True, "scored": False}
    r = client.post("/api/report", json={"message_id": done["message_id"], "reason": "별로"})
    assert r.status_code == 200 and r.json() == {"ok": True, "scored": False}


def test_like_and_dislike_become_boolean_scores_then_flush(monkeypatch):
    scores = use_fake_client(monkeypatch)
    m = reply_with_trace("b" * 32)
    assert client.post("/api/feedback", json={"message_id": m["id"], "liked": True}).json()["scored"] is True
    assert client.post("/api/feedback", json={"message_id": m["id"], "liked": False}).json()["scored"] is True
    (_, like), flush1, (_, dislike), flush2 = scores.calls
    assert flush1[0] == flush2[0] == "flush"  # 점수를 보낸 뒤, 응답 전에 flush
    for score, value in ((like, 1), (dislike, 0)):
        assert score["name"] == "user-feedback" and score["value"] == value
        assert score["data_type"] == "BOOLEAN" and score["trace_id"] == "b" * 32
    assert like["score_id"] == dislike["score_id"]  # 다시 누르면 덮어쓴다


def test_report_becomes_score_with_masked_reason_as_comment(monkeypatch):
    scores = use_fake_client(monkeypatch)
    m = reply_with_trace("c" * 32)
    r = client.post("/api/report", json={"message_id": m["id"], "reason": "틀린 답. 연락은 010-1234-5678"})
    assert r.json() == {"ok": True, "scored": True}
    (_, score), (last, _) = scores.calls
    assert score["name"] == "report" and score["value"] == 1 and score["data_type"] == "BOOLEAN"
    assert score["trace_id"] == "c" * 32 and last == "flush"
    assert "틀린 답" in score["comment"] and "010-1234-5678" not in score["comment"]


def test_cannot_score_someone_elses_or_missing_or_own_user_message(monkeypatch):
    scores = use_fake_client(monkeypatch)
    theirs = reply_with_trace("d" * 32, uid="someone-else")
    mine_sent = store.add_message(ME, "user", "내가 보낸 말", {"trace_id": "e" * 32})
    for message_id in (theirs["id"], mine_sent["id"], 987654321):
        assert client.post("/api/feedback", json={"message_id": message_id, "liked": False}).status_code == 404
        assert client.post("/api/report", json={"message_id": message_id, "reason": "x"}).status_code == 404
    assert not [c for c in scores.calls if c[0] == "score"]


def test_out_of_range_message_id_and_long_reason_are_rejected_before_the_store():
    assert client.post("/api/feedback", json={"message_id": 2**63, "liked": True}).status_code == 422
    assert client.post("/api/feedback", json={"message_id": 0, "liked": True}).status_code == 422
    assert client.post("/api/report", json={"message_id": 1, "reason": "가" * 2001}).status_code == 422


def test_supabase_get_message_always_filters_by_user_id():
    """Supabase 저장소는 secret key 로 RLS 를 건너뛰므로, 메시지 하나를 읽을 때도 user_id 조건이 꼭 붙어야 한다."""
    import httpx

    from app.store.supabase_store import SupabaseStore

    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        row = {"id": 7, "role": "assistant", "content": "답", "meta": {"trace_id": "f" * 32},
               "created_at": "2026-12-14T00:00:00+00:00"}
        mine = request.url.params.get("user_id") == "eq.user-a" and request.url.params.get("id") == "eq.7"
        return httpx.Response(200, json=[row] if mine else [])

    supabase = SupabaseStore("http://supabase.test", "test-key")
    supabase.http = httpx.Client(base_url="http://supabase.test/rest/v1", transport=httpx.MockTransport(handler))
    assert supabase.get_message("user-a", 7)["meta"]["trace_id"] == "f" * 32
    assert supabase.get_message("user-b", 7) is None
    assert all(params["user_id"].startswith("eq.") and params["id"] == "eq.7" for params in seen)


def test_reply_without_trace_id_is_not_scored(monkeypatch):
    """계측을 넣기 전에 만든 답에는 트레이스 ID 가 없다. 오류 없이 건너뛴다."""
    scores = use_fake_client(monkeypatch)
    old = store.add_message(ME, "assistant", "옛 답", {})
    assert client.post("/api/feedback", json={"message_id": old["id"], "liked": True}).json() == {"ok": True, "scored": False}
    assert not [c for c in scores.calls if c[0] == "score"]


def test_message_meta_keeps_the_trace_id_of_its_own_turn(monkeypatch):
    """진짜 Langfuse 클라이언트(메모리에만 기록)로 두 턴을 보내고, 답 메시지마다 저장된 트레이스 ID 가
    바로 그 턴의 트레이스인지 본다. 점수가 다른 트레이스에 붙지 않게 하는 고리다."""
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    real = Langfuse(public_key="pk-lf-test-feedback", secret_key="sk-lf-test-feedback", base_url="http://127.0.0.1:9",
                    environment="test", should_export_span=is_langfuse_span, span_exporter=exporter)
    monkeypatch.setattr(tracing, "_client", real)

    ids = []
    for message in ("안녕", "요즘 너무 죽고 싶어"):  # 보통 답과 안전 응답
        r = client.post("/api/chat", json={"message": message})
        ids.append(next(e for e in map(json.loads, r.text.splitlines()) if e["type"] == "done")["message_id"])
    real.flush()
    real.shutdown()  # 이 테스트가 만든 클라이언트의 백그라운드 스레드를 남기지 않는다

    turns =[span for span in exporter.get_finished_spans() if span.name == "chat-turn"]
    by_input = {span.attributes["langfuse.observation.input"]: format(span.context.trace_id, "032x") for span in turns}
    assert len(by_input) == 2
    for message_id, message in zip(ids, ("안녕", "요즘 너무 죽고 싶어")):
        saved = store.get_message(ME, message_id)["meta"]["trace_id"]
        assert saved == next(trace for text, trace in by_input.items() if message in text)
