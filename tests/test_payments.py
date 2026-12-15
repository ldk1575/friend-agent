"""결제 승인 테스트. 실제 토스페이먼츠는 부르지 않고 승인 API 호출(app.payments.confirm)을 가짜로 바꿔 끼운다.

가짜 응답 모양은 토스페이먼츠 결제 승인 문서(https://docs.tosspayments.com/reference#결제-승인)의 Payment 객체와
에러 객체({code, message})를 따른다. 승인 실패 코드는 테스트 환경 에러 재현 문서의 예(REJECT_CARD_PAYMENT)를 썼다.
"""
import uuid

import pytest
from fastapi.testclient import TestClient

from app import credits
from app.auth import User
from app.main import app, current_user, store
import app.main as main

client = TestClient(app)


class FakeToss:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, payment_key, order_id, amount, idempotency_key, test_code=None):
        self.calls.append({"paymentKey": payment_key, "orderId": order_id, "amount": amount, "key": idempotency_key})
        if self.fail:
            return 403, {"code": self.fail, "message": "한도초과 혹은 잔액부족으로 결제에 실패했습니다."}
        return 200, {"paymentKey": payment_key, "orderId": order_id, "status": "DONE", "totalAmount": amount,
                     "balanceAmount": amount, "method": "간편결제", "currency": "KRW",
                     "requestedAt": "2026-12-15T15:00:00+09:00", "approvedAt": "2026-12-15T15:00:05+09:00"}


def login_as(uid):
    app.dependency_overrides[current_user] = lambda: User(uid, anonymous=True)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(main, "CREDITS_ON", True)
    toss = FakeToss()
    monkeypatch.setattr(main.payments, "confirm", toss)
    login_as(f"buyer-{uuid.uuid4().hex[:8]}")
    yield toss
    app.dependency_overrides.pop(current_user, None)


def new_order(product="credits_100"):
    r = client.post("/api/orders", json={"product_id": product})
    assert r.status_code == 200
    return r.json()


def confirm(order, amount=None, payment_key="tgen_test_payment_key_1"):
    return client.post("/api/payments/confirm",
                       json={"paymentKey": payment_key, "orderId": order["orderId"], "amount": amount or order["amount"]})


def balance():
    return client.get("/api/credits").json()["balance"]


def purchase_rows(uid):
    return [r for r in store.credit_history(uid, 50) if r["ref"].startswith("order:")]


def test_order_uses_server_price_table(fake):
    """주문은 상품 ID 만 받고 금액 · 크레딧은 서버 상품표에서 찾으며, 주문 번호는 무작위 값이다."""
    a, b = new_order("credits_550"), new_order("credits_550")
    assert (a["amount"], a["credits"]) == (5000, 550)
    assert a["orderId"] != b["orderId"] and len(a["orderId"]) >= 20
    assert client.post("/api/orders", json={"product_id": "credits_100", "amount": 1}).json()["amount"] == 1000


def test_same_confirm_twice_gives_credits_once(fake):
    """같은 승인 요청 두 번: 크레딧은 한 번만 들어가고 + 줄은 하나, 두 번째는 첫 결과를 그대로 돌려준다."""
    uid = app.dependency_overrides[current_user]().id
    order = new_order()
    first, second = confirm(order), confirm(order)
    assert first.status_code == 200 and second.status_code == 200
    assert second.json()["already"] is True
    assert balance() == credits.FREE_CREDITS + 100
    assert len(purchase_rows(uid)) == 1
    assert len(fake.calls) == 1  # 이미 완료된 주문이면 승인 API 를 다시 부르지 않는다
    assert store.get_order(order["orderId"])["approved_at"] is not None


def test_changed_amount_is_rejected_without_calling_toss(fake):
    """금액을 바꾼 요청(1,000원 주문에 100원): 거절, 주문은 대기, 원장 그대로, 승인 API 0번."""
    order = new_order()
    r = confirm(order, amount=100)
    assert r.status_code == 400
    assert store.get_order(order["orderId"])["status"] == "pending"
    assert balance() == credits.FREE_CREDITS
    assert fake.calls == []


def test_other_users_order_is_rejected_without_calling_toss(fake):
    """다른 사용자의 주문: 404 로 거절하고 승인 API 0번, 주문 주인의 원장도 그대로."""
    order = new_order()
    owner = app.dependency_overrides[current_user]().id
    login_as(f"thief-{uuid.uuid4().hex[:8]}")
    r = confirm(order)
    assert r.status_code == 404
    assert fake.calls == []
    assert store.get_order(order["orderId"])["status"] == "pending"
    assert purchase_rows(owner) == []


def test_failed_approval_marks_order_failed(fake):
    """승인 실패: 주문은 실패, 원장에 + 줄 없음, 오류 코드를 화면에 돌려준다. 같은 주문으로 다시 승인하지 못한다."""
    uid = app.dependency_overrides[current_user]().id
    fake.fail = "REJECT_CARD_PAYMENT"
    order = new_order()
    r = confirm(order)
    assert r.status_code == 400 and r.json()["code"] == "REJECT_CARD_PAYMENT"
    assert store.get_order(order["orderId"])["status"] == "failed"
    assert purchase_rows(uid) == []
    assert confirm(order).status_code == 409


def test_same_order_always_sends_same_idempotency_key(fake):
    """승인 결과를 모르는 채 다시 부를 때도 같은 주문이면 Idempotency-Key 가 같다."""
    calls = []
    fake_results = iter([(0, {}), None])

    def flaky(payment_key, order_id, amount, key, test_code=None):
        calls.append(key)
        result = next(fake_results)
        return result if result else FakeToss()(payment_key, order_id, amount, key)

    main.payments.confirm = flaky  # fixture 의 monkeypatch 가 끝나면 원래 함수로 돌려놓는다
    order = new_order()
    assert confirm(order).status_code == 502  # 연결이 끊겨 결과를 모름 → 주문은 대기로 둔다
    assert store.get_order(order["orderId"])["status"] == "pending"
    assert confirm(order).status_code == 200
    assert len(calls) == 2 and calls[0] == calls[1]
    assert balance() == credits.FREE_CREDITS + 100


def test_fail_page_only_changes_pending_order(fake):
    """실패 페이지는 대기 중인 내 주문만 실패로 바꾸고, 완료된 주문은 그대로 둔다."""
    done = new_order()
    confirm(done)
    assert client.post(f"/api/orders/{done['orderId']}/fail", json={"code": "PAY_PROCESS_CANCELED"}).json()["changed"] is False
    assert store.get_order(done["orderId"])["status"] == "done"
    pending = new_order()
    assert client.post(f"/api/orders/{pending['orderId']}/fail", json={"code": "PAY_PROCESS_CANCELED"}).json()["changed"] is True


def test_secret_key_is_not_in_config(fake, monkeypatch):
    """시크릿 키는 /api/config 에 나가지 않는다(클라이언트 키만)."""
    monkeypatch.setenv("TOSS_SECRET_KEY", "test_gsk_should_not_leak")
    monkeypatch.setenv("TOSS_CLIENT_KEY", "test_gck_public_value")
    text = client.get("/api/config").text
    assert "test_gsk" not in text and "test_gck_public_value" in text


def test_toss_server_error_keeps_order_pending(fake, monkeypatch):
    """토스가 5xx 를 돌려주면 승인 여부를 모르는 것이므로 주문을 실패로 바꾸지 않고 대기로 둔다(같은 키로 다시 물을 수 있게)."""
    monkeypatch.setattr(main.payments, "confirm",
                        lambda *a, **k: (500, {"code": "FAILED_INTERNAL_SYSTEM_PROCESSING", "message": "내부 오류"}))
    order = new_order()
    assert confirm(order).status_code == 502
    assert store.get_order(order["orderId"])["status"] == "pending"
