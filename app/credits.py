"""크레딧 규칙과 상품표. 숫자는 이 파일 한 곳에만 둔다.

- 크레딧은 원장(credit_ledger)에 늘고 준 기록을 한 줄씩 쌓고, 잔액은 그 합계다.
- 차감은 서버(/api/chat)에서만 한다. 화면은 서버가 준 잔액과 상품표를 보여 주기만 한다.
- 원장의 참조(ref)는 유일하다. 같은 참조로 두 번 쌓으려 하면 저장소가 거절한다.
  signup:<사용자>  가입 무료 크레딧
  chat:<요청 uuid>  메시지 차감, refund-chat:<같은 uuid> 답 만들기 실패로 되돌림
  order:<주문 번호> 결제 충전
"""
import os

from app.config import env_flag

FREE_CREDITS = 20          # 가입할 때 한 번 쌓는 무료 크레딧
CREDITS_PER_MESSAGE = 1    # 메시지 하나에 빼는 크레딧
LOW_BALANCE = 10           # 이 아래면 화면이 "얼마 남지 않았어요" 띠를 보여 준다
DAILY_FREE_MESSAGES = 0    # 하루 무료 메시지. 값만 정해 두고 아직 쓰지 않는다

INSUFFICIENT_MESSAGE = "크레딧을 다 썼어요. 크레딧을 충전하면 바로 이어서 이야기할 수 있어요."

# 상품표. 화면은 GET /api/products 로 받고, 주문은 상품 ID 만 받아 금액과 크레딧을 여기서 찾는다.
PRODUCTS = [
    {"id": "credits_100", "name": "크레딧 100개", "amount": 1000, "credits": 100},
    {"id": "credits_550", "name": "크레딧 550개", "amount": 5000, "credits": 550},
    {"id": "credits_1200", "name": "크레딧 1,200개", "amount": 10000, "credits": 1200},
]
PRODUCTS_BY_ID = {p["id"]: p for p in PRODUCTS}


def enabled(settings):
    """CREDITS 를 비워 두면 Supabase 에 저장하는 서비스(STORAGE=supabase, AUTH=supabase 와 함께)에서만 켠다.

    AUTH=none 은 모든 요청이 개발용 사용자 한 명이라 돈을 받을 사용자가 없다. 노트북 실습과 기존 테스트가 이 모드로 돈다.
    STORAGE=memory 는 원장과 주문이 인스턴스 메모리에만 있어, 재시작하거나 인스턴스가 바뀌면 산 크레딧이 사라진다.
    """
    return env_flag("CREDITS", settings.storage == "supabase")


def public_products():
    return [{**p, "unit_price": round(p["amount"] / p["credits"], 2)} for p in PRODUCTS]


def toss_client_key():
    return os.environ.get("TOSS_CLIENT_KEY", "").strip()
