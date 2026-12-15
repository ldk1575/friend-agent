"""크레딧 원장 테스트. 기존 테스트는 AUTH=none(크레딧 꺼짐)으로 돌고, 여기서만 크레딧을 켠다.

사용자는 테스트마다 새로 만든다(가입 무료 크레딧을 처음부터 받게).
"""
import json
import threading
import uuid

import pytest
from fastapi.testclient import TestClient

from app import credits
from app.auth import User
from app.main import app, current_user, store
import app.main as main

client = TestClient(app)


@pytest.fixture
def user(monkeypatch):
    uid = f"credit-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(main, "CREDITS_ON", True)
    app.dependency_overrides[current_user] = lambda: User(uid, anonymous=True)
    yield uid
    app.dependency_overrides.pop(current_user, None)


def send(message="안녕"):
    return client.post("/api/chat", json={"message": message})


def test_first_visit_gets_free_credits_once(user):
    """/api/me 를 두 번 불러도 가입 무료 크레딧은 한 번만 쌓인다."""
    client.get("/api/me")
    client.get("/api/me")
    body = client.get("/api/credits").json()
    assert body["balance"] == credits.FREE_CREDITS
    assert [r["ref"] for r in body["history"]] == [f"signup:{user}"]


def test_message_spends_one_credit(user):
    """메시지 하나에 잔액이 1 줄고, 원장에 chat: 참조로 -1 줄이 생긴다(/api/me 없이 /api/chat 을 바로 불러도)."""
    r = send()
    assert r.status_code == 200
    body = client.get("/api/credits").json()
    assert body["balance"] == credits.FREE_CREDITS - 1
    assert body["history"][0]["delta"] == -1 and body["history"][0]["ref"].startswith("chat:")


def test_zero_balance_is_rejected_with_402(user):
    """잔액 0 이면 402 와 정한 본문으로 거절하고, 답을 만들지 않는다(대화 기록이 늘지 않는다)."""
    store.add_credit(user, credits.FREE_CREDITS, "signup", f"signup:{user}")
    store.add_credit(user, -credits.FREE_CREDITS, "test", f"test-drain:{user}")
    before = len(store.recent_messages(user, 50))
    r = send()
    assert r.status_code == 402
    assert r.json() == {"error": "insufficient_credits", "message": credits.INSUFFICIENT_MESSAGE, "balance": 0}
    assert len(store.recent_messages(user, 50)) == before


def test_failed_reply_is_refunded(user, monkeypatch):
    """답을 만들다 실패하면 -1 을 지우지 않고 refund-chat: +1 줄을 쌓아 잔액이 그대로다."""
    def broken(*args, **kwargs):
        raise RuntimeError("LLM down")
        yield  # 제너레이터로 만들기 위한 줄

    monkeypatch.setattr(main.agent, "run_turn", broken)
    r = send()
    events = [json.loads(line) for line in r.text.splitlines()]
    assert events[-1]["type"] == "error"
    body = client.get("/api/credits").json()
    assert body["balance"] == credits.FREE_CREDITS
    assert [h["delta"] for h in body["history"][:2]] == [1, -1]


def test_delete_my_data_keeps_ledger(user):
    """내 데이터 전체 삭제 뒤에도 원장이 남아, 가입 무료 크레딧을 다시 받지 못한다."""
    send()
    client.delete("/api/data")
    main._signup_checked.discard(user)  # 서버를 새로 띄운 것과 같게
    assert client.get("/api/credits").json()["balance"] == credits.FREE_CREDITS - 1


def test_concurrent_spend_cannot_overdraw(user):
    """잔액 1 에서 차감 두 개가 동시에 와도 하나만 통과한다(잔액 확인과 차감이 한 덩어리)."""
    store.add_credit(user, 1, "test", f"test-one:{user}")
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(store.spend_credit(user, 1, "chat", f"race:{user}:{i}")))
               for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results, key=lambda x: x is None) == [0, None]
    assert store.credit_balance(user) == 0


def test_credits_off_without_login_mode():
    """AUTH=none(개발용 사용자 한 명)에서는 크레딧이 꺼져 있고 화면에도 그렇게 알린다."""
    assert main.CREDITS_ON is False
    assert client.get("/api/credits").json() == {"enabled": False}
    assert client.get("/api/config").json()["credits_enabled"] is False
