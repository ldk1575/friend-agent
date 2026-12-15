"""AI 친구 에이전트 서비스.

화면(/)과 API를 FastAPI 하나가 함께 제공한다.
- /health, /version: 서비스 상태와 배포 버전
- /api/config: 화면이 쓰는 설정(로그인 방식, 개발용 패널 표시 여부)
- /api/character, /api/settings: 캐릭터와 사용자 설정
- /api/chat: 메시지 한 턴. 결과를 이벤트(JSON 한 줄씩)로 스트리밍한다
- /api/greeting: 앱을 열 때 먼저 말 걸기
- /api/ocr: 사진 속 글자 읽기(OCR_ENABLED=true 일 때)
- /api/feedback, /api/report: 답에 대한 좋아요, 별로예요, 신고(Langfuse 점수로 보낸다)
- /api/memories, /api/reminders, /api/data: 기억, 약속, 내 데이터 관리
- /api/credits, /api/products, /api/orders, /api/payments/confirm: 크레딧 원장과 토스페이먼츠 테스트 결제
- /pay/success, /pay/fail: 결제위젯이 돌아오는 성공 · 실패 페이지
"""
import html
import json
import os
import secrets
import time
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import agent, credits, ocr, payments, tracing, when
from app.auth import Auth, User
from app.config import ROOT, load_settings
from app.llm import make_llm
from app.logs import log
from app.persona import DEFAULT_CHARACTER, OPTIONS, build_persona, clean_character
from app.store.base import make_store
from app.tools import CITIES

settings = load_settings()  # 꼭 필요한 값이 없으면 여기서 종료한다
llm = make_llm(settings)
store = make_store(settings)
current_user = Auth(settings)
tracing.setup()  # Langfuse 키가 없으면 계측을 끄고 앱은 그대로 돈다
CREDITS_ON = credits.enabled(settings)  # 테스트는 이 값을 바꿔 끼워 크레딧을 켠다

# FastAPI 가 스스로 만드는 OpenTelemetry 기록을 끈다. 켜 두면 Langfuse 관찰 단위가 그 요청 기록 아래에 붙어
# Cloud Run 에서 트레이스가 빠지거나 엉뚱하게 묶인다.
app = FastAPI(title="AI 친구 에이전트", telemetry={"tracing": False})

# 시작 지연 스위치(배포 실습용). 포트는 바로 열지만 정한 시간 동안은 준비 중이라 모든 요청에 503을 돌려준다.
# AI 서비스가 시작할 때 모델 설정이나 색인을 불러오느라 늦게 준비되는 상황을 흉내 낸다. 기본값 0(끔).
SLOW_START_SECONDS = float(os.environ.get("SLOW_START_SECONDS", "0") or 0)
READY_AT = time.time() + SLOW_START_SECONDS
if SLOW_START_SECONDS:
    log("WARNING", f"시작 지연 스위치가 켜져 있습니다. {SLOW_START_SECONDS:.0f}초 동안 준비 중으로 응답합니다.")


@app.middleware("http")
async def not_ready_yet(request, call_next):
    if time.time() < READY_AT:
        return JSONResponse({"status": "starting"}, status_code=503)
    return await call_next(request)


def get_llm():
    """테스트에서는 이 함수를 가짜 LLM을 돌려주는 함수로 바꿔 끼운다."""
    return llm


class ChatRequest(BaseModel):
    message: str


class SettingsRequest(BaseModel):
    location: str | None = None
    timezone: str | None = None


MessageId = Annotated[int, Field(gt=0, lt=2**63)]  # DB 의 bigint 범위. 벗어난 번호는 저장소까지 가지 않고 422


class ReportRequest(BaseModel):
    message_id: MessageId
    reason: str = Field("", max_length=2000)


class OrderRequest(BaseModel):
    product_id: str = Field(max_length=40)  # 화면은 상품 ID 만 보낸다. 금액은 서버가 상품표에서 찾는다


class ConfirmRequest(BaseModel):
    paymentKey: str = Field(min_length=1, max_length=200)
    orderId: str = Field(min_length=6, max_length=64)
    amount: int


class FailRequest(BaseModel):
    code: str = Field("", max_length=100)


class FeedbackRequest(BaseModel):
    message_id: MessageId
    liked: bool  # 좋아요 True, 별로예요 False


@app.get("/", response_class=HTMLResponse)
def home():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    banner = "" if settings.env in ("production", "local") else f'<div class="banner">테스트 환경 ({settings.env})</div>'
    if os.environ.get("BANNER"):  # 이미지를 새로 만들지 않고 환경변수만 바꿔 새 리비전을 만들 때 쓰는 화면 문구
        banner += f'<div class="banner">{html.escape(os.environ["BANNER"][:80])}</div>'
    return page.replace("<!--ENV_BANNER-->", banner)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"commit": settings.commit, "revision": settings.revision, "env": settings.env,
            "llm": settings.provider, "model": settings.model, "storage": settings.storage, "auth": settings.auth,
            "banner": os.environ.get("BANNER", "")}


@app.get("/api/config")
def config():
    # publishable key 는 브라우저에 공개해도 되는 키다. secret key 는 절대 여기에 넣지 않는다.
    return {"env": settings.env, "auth": settings.auth, "storage": settings.storage,
            "supabase_url": settings.supabase_url if settings.auth == "supabase" else "",
            "supabase_publishable_key": settings.supabase_publishable_key if settings.auth == "supabase" else "",
            "google_login": settings.google_login, "show_turn_panel": settings.show_turn_panel,
            "ocr_enabled": settings.ocr_enabled,
            # 클라이언트 키는 화면에 공개되는 키다. 시크릿 키(TOSS_SECRET_KEY)는 여기에 넣지 않는다.
            "credits_enabled": CREDITS_ON, "toss_client_key": credits.toss_client_key() if CREDITS_ON else "",
            "options": OPTIONS, "cities": list(CITIES)}


@app.get("/api/me")
def me(user: User = Depends(current_user)):
    grant_signup(user.id)
    return {"id": user.id, "anonymous": user.anonymous, "email": user.email,
            "has_character": store.get_character(user.id) is not None}


# ── 캐릭터와 설정 ──────────────────────────────────────────────────

@app.get("/api/character")
def get_character(user: User = Depends(current_user)):
    c = store.get_character(user.id)
    return {"character": c or DEFAULT_CHARACTER, "saved": c is not None}


@app.put("/api/character")
def put_character(data: dict, user: User = Depends(current_user)):
    c = clean_character(data)
    store.save_character(user.id, c)
    log("INFO", "캐릭터 저장")
    return {"character": c}


@app.post("/api/character/preview")
def preview_character(data: dict):
    return {"prompt": build_persona(clean_character(data))}


@app.get("/api/settings")
def get_settings(user: User = Depends(current_user)):
    return store.get_settings(user.id)


@app.put("/api/settings")
def put_settings(req: SettingsRequest, user: User = Depends(current_user)):
    changes = {}
    if req.location in CITIES:
        changes["location"] = req.location
    if req.timezone:
        changes["timezone"] = req.timezone if req.timezone == "Asia/Seoul" else "Asia/Seoul"  # 지금은 한국 시간만
    store.save_settings(user.id, changes)
    return store.get_settings(user.id)


# ── 대화 ───────────────────────────────────────────────────────────

@app.get("/api/messages")
def messages(user: User = Depends(current_user)):
    show = settings.show_turn_panel
    return [{"id": m["id"], "role": m["role"], "content": m["content"],
             "meta": m["meta"] if show else {}, "created_at": m["created_at"].isoformat()}
            for m in store.recent_messages(user.id, 50)]


@app.post("/api/chat")
def chat(req: ChatRequest, user: User = Depends(current_user), model=Depends(get_llm)):
    message = req.message.strip()[:1000]
    if not message:
        raise HTTPException(400, "메시지가 비어 있습니다")
    charge = spend_for_message(user.id)  # 받자마자 차감. 모자라면 여기서 402 로 거절한다

    def events():
        turn = agent.run_turn(message, user.id, model, store, settings.show_turn_panel)
        try:
            for event in turn:
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        except Exception as error:
            log("ERROR", "대화 처리 실패", error=type(error).__name__)
            refund_message(user.id, charge)  # 답을 못 만들었으면 되돌리는 줄을 쌓는다
            yield json.dumps({"type": "error", "message": "답을 만들지 못했어요. 잠시 뒤 다시 보내 주세요."}, ensure_ascii=False) + "\n"
        finally:
            turn.close()      # 연결이 끊겨도 트레이스 chat-turn 을 닫고
            tracing.flush()   # 응답을 닫기 전에 기록을 보낸다(Cloud Run 은 응답 뒤 CPU 를 거의 주지 않는다)

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/greeting")
def greeting(user: User = Depends(current_user), model=Depends(get_llm)):
    try:
        return {"greeting": agent.greet(user.id, model, store)}
    finally:
        tracing.flush()  # 트레이스 greeting 을 응답 전에 보낸다


@app.post("/api/ocr")
async def read_photo(photo: UploadFile, user: User = Depends(current_user)):
    if not settings.ocr_enabled:
        raise HTTPException(404, "사진 글자 읽기가 꺼져 있습니다")
    try:
        return {"text": ocr.read_text(await photo.read())}
    except ocr.OcrError as error:
        raise HTTPException(500, str(error)) from error


def own_reply(user, message_id):
    """로그인한 사용자가 받은 답 메시지만 돌려준다. 남의 메시지, 없는 번호, 내가 보낸 메시지는 모두 404 다.
    (남의 메시지인지 없는 번호인지 구분해 알려 주지 않는다)"""
    m = store.get_message(user.id, message_id)
    if not m or m["role"] != "assistant":
        raise HTTPException(404, "메시지를 찾을 수 없습니다")
    return m


@app.post("/api/feedback")
def feedback(req: FeedbackRequest, user: User = Depends(current_user)):
    """좋아요, 별로예요를 그 답의 트레이스에 Langfuse 점수 user-feedback(1 또는 0)으로 붙인다."""
    m = own_reply(user, req.message_id)
    try:
        scored = tracing.score(m["meta"].get("trace_id"), "user-feedback", req.liked)
    finally:
        tracing.flush()  # 응답을 닫기 전에 점수를 보낸다
    log("INFO", "답변 반응", message_id=req.message_id, liked=req.liked, scored=scored)
    return {"ok": True, "scored": scored}


@app.post("/api/report")
def report(req: ReportRequest, user: User = Depends(current_user)):
    """신고를 그 답의 트레이스에 Langfuse 점수 report(1)로 붙인다. 사유는 점수의 comment 로 보낸다."""
    m = own_reply(user, req.message_id)
    try:
        scored = tracing.score(m["meta"].get("trace_id"), "report", True, comment=req.reason.strip())
    finally:
        tracing.flush()
    # 로그에는 사유 원문을 남기지 않는다. 길이만 남긴다.
    log("WARNING", "부적절한 답변 신고", message_id=req.message_id, reason_length=len(req.reason), scored=scored)
    return {"ok": True, "scored": scored}


# ── 기억, 약속, 내 데이터 ───────────────────────────────────────────

@app.get("/api/memories")
def list_memories(user: User = Depends(current_user)):
    return [{"id": m["id"], "kind": m["kind"], "text": m["text"]} for m in store.list_memories(user.id)]


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: int, user: User = Depends(current_user)):
    store.delete_memory(user.id, memory_id)
    return {"ok": True}


@app.delete("/api/memories")
def clear_memories(user: User = Depends(current_user)):
    store.clear_memories(user.id)
    return {"ok": True}


@app.get("/api/reminders")
def list_reminders(user: User = Depends(current_user)):
    tz = when.now_in(store.get_settings(user.id)["timezone"]).tzinfo
    return [{"id": r["id"], "text": r["text"], "status": r["status"],
             "due_label": when.label(r["due_at"].astimezone(tz))} for r in store.list_reminders(user.id)]


@app.delete("/api/reminders/{reminder_id}")
def cancel_reminder(reminder_id: int, user: User = Depends(current_user)):
    store.cancel_reminder(user.id, reminder_id)
    return {"ok": True}


@app.delete("/api/data")
def delete_data(user: User = Depends(current_user)):
    store.delete_all(user.id)  # 크레딧 원장과 주문은 지우지 않는다
    log("INFO", "사용자 데이터 전체 삭제")
    return {"ok": True}


# ── 크레딧 원장 ────────────────────────────────────────────────────
# 크레딧을 늘리는 곳은 grant_signup(가입 무료)과 confirm_payment(결제 승인) 두 곳뿐이다.

_signup_checked = set()  # 이 인스턴스에서 가입 크레딧을 이미 확인한 사용자. 원장 ref 가 유일하므로 없어도 두 번 쌓이지 않는다


def grant_signup(uid):
    if not CREDITS_ON or uid in _signup_checked:
        return
    try:
        if store.add_credit(uid, credits.FREE_CREDITS, "signup", f"signup:{uid}"):
            log("INFO", "가입 무료 크레딧 지급", credits=credits.FREE_CREDITS)
        _signup_checked.add(uid)
    except Exception as error:  # 원장 쓰기가 잠깐 실패해도 화면은 뜨게 한다. 다음 요청에서 다시 쌓는다
        log("ERROR", "가입 무료 크레딧 지급 실패", error=type(error).__name__)


def spend_for_message(uid):
    """메시지 하나를 받자마자 원장에 -1 을 쌓는다. 돌려준 참조는 실패 때 되돌리는 줄에 쓴다."""
    if not CREDITS_ON:
        return None
    grant_signup(uid)  # 화면을 거치지 않고 /api/chat 을 먼저 부른 사용자도 가입 크레딧을 받는다
    ref = uuid.uuid4().hex
    if store.spend_credit(uid, credits.CREDITS_PER_MESSAGE, "chat", f"chat:{ref}") is None:
        raise HTTPException(402, detail={"error": "insufficient_credits", "message": credits.INSUFFICIENT_MESSAGE,
                                         "balance": store.credit_balance(uid)})
    return ref


def refund_message(uid, ref):
    if ref:
        store.add_credit(uid, credits.CREDITS_PER_MESSAGE, "refund-chat", f"refund-chat:{ref}")


def credits_state(uid):
    balance = store.credit_balance(uid)
    return {"enabled": True, "balance": balance, "low": balance <= credits.LOW_BALANCE,
            "per_message": credits.CREDITS_PER_MESSAGE, "free_credits": credits.FREE_CREDITS,
            "low_balance": credits.LOW_BALANCE}


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    # 402 는 본문을 {"error", "message", "balance"} 그대로 돌려준다(화면이 error 를 읽어 크레딧 안내를 띄운다)
    if isinstance(exc.detail, dict):
        return JSONResponse(exc.detail, status_code=exc.status_code, headers=exc.headers)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)


@app.get("/api/credits")
def get_credits(user: User = Depends(current_user)):
    if not CREDITS_ON:
        return {"enabled": False}
    grant_signup(user.id)
    history = [{"delta": r["delta"], "reason": r["reason"], "ref": r["ref"], "created_at": r["created_at"].isoformat()}
               for r in store.credit_history(user.id, 10)]
    return {**credits_state(user.id), "history": history}


# ── 결제(토스페이먼츠 결제위젯 v2) ─────────────────────────────────

def require_credits():
    if not CREDITS_ON:
        raise HTTPException(404, "크레딧 기능이 꺼져 있습니다")


@app.get("/api/products")
def products():
    return {"products": credits.public_products()}


@app.post("/api/orders")
def create_order(req: OrderRequest, user: User = Depends(current_user)):
    require_credits()
    product = credits.PRODUCTS_BY_ID.get(req.product_id)
    if not product:
        raise HTTPException(400, "알 수 없는 상품입니다")
    order_id = "ord_" + secrets.token_urlsafe(24)        # 추측할 수 없는 무작위 값(36자)
    idem = "confirm_" + secrets.token_urlsafe(24)         # 승인 API 의 Idempotency-Key. 주문마다 한 번 정해 저장한다
    store.create_order(user.id, order_id, product["id"], product["amount"], product["credits"], idem)
    log("INFO", "주문 생성", orderId=order_id, product=product["id"], amount=product["amount"])
    return {"orderId": order_id, "amount": product["amount"], "orderName": product["name"], "credits": product["credits"]}


@app.post("/api/payments/confirm")
def confirm_payment(req: ConfirmRequest, user: User = Depends(current_user)):
    """승인 전에 세 가지(내 주문인가, 대기 상태인가, 금액이 같은가)를 확인하고, 하나라도 다르면 승인 API 를 부르지 않는다."""
    require_credits()
    order = store.get_order(req.orderId)
    if not order or order["user_id"] != user.id:
        raise HTTPException(404, "주문을 찾을 수 없습니다")   # 남의 주문인지 없는 주문인지 구별해 알려 주지 않는다
    if order["status"] == "done":
        # 같은 승인 요청이 다시 왔다(새로고침, 재전송). 첫 처리 결과를 그대로 돌려주고 크레딧은 더 주지 않는다
        if order["payment_key"] == req.paymentKey:
            return {"ok": True, "already": True, "credits": order["credits"], **credits_state(user.id)}
        raise HTTPException(409, "이미 처리된 주문입니다")
    if order["status"] != "pending":
        raise HTTPException(409, "실패했거나 취소된 주문입니다")
    if req.amount != order["amount"]:
        log("WARNING", "결제 금액 불일치로 승인 거절", orderId=order["order_id"])
        raise HTTPException(400, "결제 금액이 주문과 다릅니다")

    status, data = payments.confirm(req.paymentKey, order["order_id"], order["amount"], order["idempotency_key"])
    if status == 200 and data.get("status") == "DONE":
        if data.get("totalAmount") != order["amount"]:  # 승인 금액은 우리가 보낸 금액이라 다를 일이 없다. 다르면 대사에서 찾게 남긴다
            log("ERROR", "승인 금액이 주문과 다름", orderId=order["order_id"])
        approved = datetime.fromisoformat(data["approvedAt"]) if data.get("approvedAt") else datetime.now().astimezone()
        if not store.complete_order(order["order_id"], req.paymentKey, approved):
            now = store.get_order(order["order_id"]) or {}
            if now.get("status") != "done":  # 토스는 승인했는데 우리 주문이 대기가 아니다(실패 페이지와 경쟁 등). 대사로 맞춘다
                log("ERROR", "승인됐지만 주문을 완료로 바꾸지 못함", orderId=order["order_id"], status=now.get("status"))
                raise HTTPException(409, "결제는 승인됐지만 크레딧 지급을 확인하지 못했습니다. 주문 번호로 문의해 주세요.")
        return {"ok": True, "already": False, "credits": order["credits"], **credits_state(user.id)}
    if status == 0 or status >= 500 or data.get("code") in ("ALREADY_PROCESSED_PAYMENT", "IDEMPOTENT_REQUEST_PROCESSING"):
        # 승인이 됐는지 모르는 상태다. 주문을 실패로 바꾸지 않고 대기로 둔 채 같은 키로 다시 물을 수 있게 한다
        raise HTTPException(502, "결제 승인 결과를 확인하지 못했습니다. 잠시 뒤 다시 시도해 주세요.")
    code = data.get("code") or f"HTTP_{status}"
    store.fail_order(user.id, order["order_id"], code)
    raise HTTPException(400, detail={"error": "payment_failed", "code": code,
                                     "message": data.get("message") or "결제를 승인하지 못했습니다."})


@app.post("/api/orders/{order_id}/fail")
def fail_order(order_id: str, req: FailRequest, user: User = Depends(current_user)):
    """실패 페이지가 부른다. 대기 상태인 내 주문만 실패로 바꾼다(완료된 주문은 그대로)."""
    require_credits()
    return {"changed": store.fail_order(user.id, order_id[:64], req.code[:100] or "FAILED")}


@app.get("/pay/success", response_class=HTMLResponse)
def pay_success():
    return (ROOT / "static" / "pay_success.html").read_text(encoding="utf-8")


@app.get("/pay/fail", response_class=HTMLResponse)
def pay_fail():
    return (ROOT / "static" / "pay_fail.html").read_text(encoding="utf-8")
