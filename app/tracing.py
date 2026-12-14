"""Langfuse 계측(관측). 한 턴에서 무슨 일이 어떤 순서로 일어났는지 Langfuse 에 기록한다.

관찰 단위(이름은 바꾸지 않는다)
- chat-turn(트레이스): 메시지 한 턴. 아래가 그 안에 들어간다.
  safety(span) → choose-tools(generation) → tool:<도구 이름>(span) → reply(generation)
  → memory-update(generation) → memory-summary(generation, 요약할 때만)
- greeting(트레이스): 앱을 열 때 먼저 말 걸기. 모델 호출 하나라 트레이스 자체를 generation 으로 둔다.

지키는 것
- LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 없으면 계측을 끈다. 앱은 그대로 돈다.
- 원문은 남기되, 보내기 전에 전화번호, 이메일, 카드 번호를 가린다(mask).
- Langfuse 에는 이 파일이 만든 관찰 단위만 보낸다. 라이브러리가 스스로 만드는 OpenTelemetry 기록은
  보내지 않는다(should_export_span=is_langfuse_span).
- 트레이스 속성(user_id, session_id, version, metadata, tags)은 propagate_attributes 로 붙인다.
  다만 한 턴 전체를 with 로 감싸지 않고, 관찰 단위를 하나 만들 때마다 그 순간만 감싼다(아래 이유와 같다).
  environment 는 클라이언트를 만들 때 ENV 로 정한다.
- 사용자 반응은 점수로 보낸다(create_score). user-feedback 은 좋아요 1, 별로예요 0, report 는 신고 1. 모두 BOOLEAN.
  어느 트레이스에 붙일지는 답 메시지의 meta 에 저장해 둔 트레이스 ID 로 찾는다.
- '지금 기록 중인 단위'를 자동으로 잇는 방식(@observe, start_as_current_observation)은 쓰지 않는다.
  /api/chat 은 스트리밍이라 한 턴이 여러 스레드에 나뉘어 실행되는데, 그 방식은 부모 정보를 스레드별로 들고 있어서
  단위가 엉뚱한 부모에 붙거나 닫히지 않을 수 있다. 그래서 부모 객체에서 직접 만들고(start_observation) 직접 닫는다(end).

근거 문서(Python SDK v5)
- https://langfuse.com/docs/observability/sdk/python/instrumentation
- https://langfuse.com/docs/observability/sdk/python/advanced-usage
- https://langfuse.com/docs/observability/features/masking
- https://langfuse.com/docs/observability/features/token-and-cost-tracking
- https://langfuse.com/docs/observability/features/environments
- https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk
"""
import os
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.logs import log

KST = ZoneInfo("Asia/Seoul")

_client = None
_base = {"version": "local", "commit": "local"}  # 모든 트레이스에 붙일 배포 정보. setup() 이 채운다

# 가릴 패턴. 카드 번호(15~16자리)를 전화번호보다 먼저 가린다.
MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[이메일]"),
    (re.compile(r"(?<!\d)\d{4}(?:[ -]?\d{4}){2}[ -]?\d{3,4}(?!\d)"), "[카드 번호]"),
    (re.compile(r"(?<!\d)0\d{1,2}[ -]?\d{3,4}[ -]?\d{4}(?!\d)"), "[전화번호]"),
]


def mask_text(text):
    for pattern, label in MASKS:
        text = pattern.sub(label, text)
    return text


def mask(*, data, **kwargs):
    """Langfuse 가 입력, 출력, metadata 를 보내기 전에 부르는 가리기 함수. 안쪽까지 내려가며 글자만 바꾼다."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {key: mask(data=value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(data=value) for value in data]
    return data


def setup():
    """앱을 시작할 때 한 번 부른다. 키가 없으면 계측을 끄고 None 을 돌려준다."""
    global _client
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip() and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()):
        _client = None
        log("INFO", "Langfuse 키가 없어 계측을 끕니다.")
        return None
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span

    # 배포 정보. Cloud Run 은 리비전 이름을 K_REVISION 에 넣어 준다. 배포 워크플로가 커밋을 COMMIT_SHA 에 넣는다.
    _base.update(version=os.environ.get("K_REVISION", "").strip() or "local",
                 commit=os.environ.get("COMMIT_SHA", "").strip()[:40] or "local")
    # Langfuse 환경 이름 규칙: 소문자, 숫자, -, _ 만 쓰고 40자 이하
    environment = re.sub(r"[^a-z0-9_-]", "-", os.environ.get("ENV", "").strip().lower())[:40] or "local"
    # 주소는 LANGFUSE_BASE_URL 환경변수에서 읽는다(키 두 개도 환경변수에서 읽는다).
    _client = Langfuse(mask=mask, should_export_span=is_langfuse_span, environment=environment)
    log("INFO", "Langfuse 계측을 켭니다.", environment=environment, version=_base["version"])
    return _client


def session_id(uid, now=None):
    """대화방이 따로 없고 대화가 이어지므로, 한국 날짜 하루치를 세션 하나로 본다."""
    now = now or datetime.now(timezone.utc)
    return f"{uid}-{now.astimezone(KST):%Y-%m-%d}"


def _propagate(attrs):
    from langfuse import propagate_attributes

    return propagate_attributes(**attrs)


class _Node:
    """관찰 단위 하나와 그 트레이스의 속성 묶음. 자식을 만들 때마다 그 순간만 propagate_attributes 로 감싸 속성을 붙인다.

    한 턴 전체를 with 로 감싸지 않는 이유: /api/chat 은 스트리밍이라 한 턴이 여러 스레드에 나뉘어 실행되고,
    propagate_attributes 가 걸어 둔 속성은 그 스레드의 '지금 흐름'에만 있어서 다음 조각에서 사라질 수 있다.
    """

    def __init__(self, obs, attrs):
        self._obs = obs
        self._attrs = attrs  # 같은 트레이스의 단위들이 같은 dict 를 나눠 쓴다

    @property
    def trace_id(self):
        return self._obs.trace_id

    def start_observation(self, **fields):
        with _propagate(self._attrs):
            return _Node(self._obs.start_observation(**fields), self._attrs)

    def update(self, **fields):
        self._obs.update(**fields)
        return self

    def end(self, **kwargs):
        self._obs.end(**kwargs)
        return self

    def set_trace(self, tags=None, metadata=None):
        """턴 중간에 알게 된 트레이스 속성을 더한다. 이 뒤에 만드는 관찰 단위부터 붙는다."""
        if tags:
            self._attrs["tags"] = sorted(set(self._attrs.get("tags", [])) | set(tags))
        if metadata:
            self._attrs["metadata"] = {**self._attrs.get("metadata", {}), **metadata}
        return self


class _Nothing:
    """계측이 꺼졌을 때 쓰는 대역. 관찰 단위와 같은 메서드를 갖고 아무것도 하지 않는다."""

    trace_id = None

    def start_observation(self, **kwargs):
        return self

    def update(self, **kwargs):
        return self

    def end(self, **kwargs):
        return self

    def set_trace(self, tags=None, metadata=None):
        return self


NOTHING = _Nothing()


def start_trace(name, as_type="span", user_id=None, **fields):
    """트레이스(맨 위 관찰 단위)를 연다. 연 쪽이 end() 로 닫는다.

    user_id 는 서버가 로그인으로 확인한 사용자 ID 만 넘긴다(이메일은 넣지 않는다).
    """
    if _client is None:
        return NOTHING
    attrs = {"version": _base["version"], "metadata": {"commit": _base["commit"]}}
    if user_id is not None:
        attrs.update(user_id=str(user_id), session_id=session_id(user_id))
    with _propagate(attrs):
        obs = _client.start_observation(name=name, as_type=as_type, **fields)
    return _Node(obs, attrs)


def flush():
    """쌓아 둔 기록을 지금 보낸다. Cloud Run 은 응답을 닫으면 CPU 를 거의 주지 않으므로 응답을 닫기 전에 부른다."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as error:  # 기록을 못 보내도 사용자 응답은 막지 않는다
        log("WARNING", "Langfuse 기록 전송 실패", error=type(error).__name__)


def trace_meta(trace):
    """답 메시지의 meta 에 넣을 트레이스 ID. 나중에 좋아요, 별로예요, 신고를 이 트레이스의 점수로 붙이는 데 쓴다.
    계측이 꺼져 있으면 아무것도 넣지 않는다."""
    return {"trace_id": trace.trace_id} if trace.trace_id else {}


def score(trace_id, name, value, comment=None):
    """트레이스에 BOOLEAN 점수(1 또는 0)를 붙인다. 보낼 목록에 넣었으면 True(실제 전송은 flush 가 한다).

    계측이 꺼져 있거나 그 메시지에 트레이스 ID 가 없으면(계측 전에 만든 답) 건너뛰고 False 를 돌려준다.
    같은 트레이스의 같은 이름 점수는 같은 score_id 로 보내, 다시 누르면 새로 쌓이지 않고 덮어쓴다.
    comment 는 사용자가 쓴 글이라 보내기 전에 전화번호, 이메일, 카드 번호를 가린다.
    """
    if _client is None or not trace_id:
        return False
    try:
        _client.create_score(name=name, value=1 if value else 0, data_type="BOOLEAN", trace_id=trace_id,
                             score_id=f"{trace_id}-{name}", comment=mask_text(comment)[:500] if comment else None)
        return True
    except Exception as error:  # 점수를 못 보내도 사용자 응답은 막지 않는다
        log("WARNING", "Langfuse 점수 전송 실패", error=type(error).__name__)
        return False


def model_name(llm):
    return getattr(llm, "model", None) or "unknown"


def _usage(usage):
    return {"usage_details": dict(usage)} if usage else {}


class TracedLLM:
    """LLM 을 감싸 호출 하나를 generation 하나로 기록한다. 나머지 속성(can_reason, model)은 원래 LLM 것을 쓴다.

    gen 을 주면 그 generation 에 기록한다(닫는 것은 만든 쪽).
    없으면 호출할 때 parent 아래에 name 으로 새로 만들고 호출이 끝나면 닫는다(부를 때만 생기는 memory-summary 용).
    """

    def __init__(self, llm, parent, name, gen=None):
        self._llm = llm
        self._parent = parent
        self._name = name
        self._gen = gen

    def __getattr__(self, attr):
        return getattr(self._llm, attr)

    def _open(self, input):
        if self._gen is not None:
            self._gen.update(input=input, model=model_name(self._llm))
            return self._gen, False
        gen = self._parent.start_observation(name=self._name, as_type="generation",
                                             model=model_name(self._llm), input=input)
        return gen, True

    def _call(self, input, run):
        gen, own = self._open(input)
        usage = {}
        try:
            result = run(usage)
            gen.update(output=result, **_usage(usage))
            return result
        except Exception as error:
            gen.update(level="ERROR", status_message=type(error).__name__, **_usage(usage))
            raise
        finally:
            if own:
                gen.end()

    def complete_json(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._call(messages, lambda usage: self._llm.complete_json(system, user, usage=usage))

    def complete_text(self, messages):
        return self._call(messages, lambda usage: self._llm.complete_text(messages, usage=usage))

    def chat_stream(self, messages):
        gen, own = self._open(messages)
        usage, text, first = {}, "", None
        try:
            for chunk in self._llm.chat_stream(messages, usage=usage):
                if first is None:  # 답의 첫 글자가 나온 시각
                    first = datetime.now(timezone.utc)
                    gen.update(completion_start_time=first)
                text += chunk
                yield chunk
        except Exception as error:
            gen.update(level="ERROR", status_message=type(error).__name__)
            raise
        finally:
            gen.update(output=text, **_usage(usage))
            if own:
                gen.end()
