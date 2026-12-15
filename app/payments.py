"""토스페이먼츠 결제 승인 API 호출.

근거 문서(2026-12-15 확인)
- 결제위젯(주문서형) v2 연동: https://docs.tosspayments.com/guides/v2/payment-widget/integration
- 결제 승인 API: https://docs.tosspayments.com/reference#결제-승인  (POST /v1/payments/confirm)
- 인증 · 멱등키 · 테스트 에러 재현: https://docs.tosspayments.com/reference/using-api/authorization
  인증은 Basic base64("{시크릿 키}:"), 멱등키는 Idempotency-Key 헤더(300자 이하, 15일 유지).
  같은 키로 다시 부르면 첫 응답을 그대로 돌려주고, 첫 요청이 처리 중이면 409 IDEMPOTENT_REQUEST_PROCESSING.

시크릿 키는 TOSS_SECRET_KEY 에서만 읽는다. 키와 paymentKey 전체는 로그에 남기지 않는다.
테스트에서는 confirm 을 가짜 함수로 바꿔 끼운다(실제 토스페이먼츠를 부르지 않는다).
"""
import base64
import os
import time

import httpx

from app.logs import log

CONFIRM_URL = "https://api.tosspayments.com/v1/payments/confirm"
RETRY_CODES = {"IDEMPOTENT_REQUEST_PROCESSING"}


def masked(payment_key):
    return f"{payment_key[:6]}…({len(payment_key)}자)" if payment_key else ""


def confirm(payment_key, order_id, amount, idempotency_key, test_code=None):
    """승인 API 를 부르고 (HTTP 상태, 응답 JSON) 을 돌려준다. 네트워크 오류면 (0, {}) 을 돌려준다.

    같은 주문은 몇 번을 다시 불러도 같은 Idempotency-Key 로 부른다(키는 주문을 만들 때 정해 저장해 둔다).
    """
    secret = os.environ.get("TOSS_SECRET_KEY", "").strip()
    if not secret:
        log("ERROR", "TOSS_SECRET_KEY 가 없어 결제 승인을 부르지 못했습니다.", orderId=order_id)
        return 0, {"code": "NO_SECRET_KEY", "message": "결제 설정이 끝나지 않았습니다."}
    auth = base64.b64encode(f"{secret}:".encode()).decode()
    headers = {"Authorization": f"Basic {auth}", "Content-Type": "application/json", "Idempotency-Key": idempotency_key}
    if test_code:  # 테스트 키일 때만 동작한다. 승인 실패를 일부러 만들어 볼 때 쓴다
        headers["TossPayments-Test-Code"] = test_code
    body = {"paymentKey": payment_key, "orderId": order_id, "amount": amount}
    for attempt in range(1, 4):
        log("INFO", "결제 승인 API 호출", orderId=order_id, idempotencyKey=idempotency_key[:16] + "…",
            paymentKey=masked(payment_key), attempt=attempt)
        try:
            r = httpx.post(CONFIRM_URL, json=body, headers=headers, timeout=30)
        except httpx.HTTPError as error:
            log("ERROR", "결제 승인 API 연결 실패", orderId=order_id, error=type(error).__name__)
            return 0, {}
        try:
            data = r.json() if r.content else {}
        except ValueError:  # 게이트웨이 오류 페이지처럼 JSON 이 아닌 응답
            data = {}
        if r.status_code == 409 and data.get("code") in RETRY_CODES and attempt < 3:
            time.sleep(1)  # 첫 요청이 아직 처리 중이다. 키를 바꾸지 않고 같은 키로 다시 묻는다
            continue
        log("INFO", "결제 승인 API 응답", orderId=order_id, status=r.status_code,
            code=data.get("code", ""), paymentStatus=data.get("status", ""))
        return r.status_code, data
    return r.status_code, data
