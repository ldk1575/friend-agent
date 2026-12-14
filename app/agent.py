"""메시지 하나를 처리하는 흐름(한 턴).

① 안전장치: 위기 표현이면 정해진 안전 응답으로 끝낸다(코드 규칙).
② 도구 선택: 모델이 도구를 0~2개 고른다. 확신이 낮으면 되묻는다(router.py).
③ 도구 실행: 날씨, 미세먼지, 공휴일, 약속(tools.py).
④ 답 생성: 캐릭터 지시문 + 기억 + 도구 결과 + 최근 대화로 답을 스트리밍한다.
⑤ 기억 정리: 답을 다 보낸 뒤 같은 요청 안에서 기억 메모와 대화 요약을 갱신한다(memory.py).
   Cloud Run 기본 설정(요청 기반 과금)에서는 응답이 끝난 뒤 CPU가 거의 주어지지 않아서,
   응답 뒤 백그라운드로 돌리면 기억 정리가 멈추거나 늦어진다. 그래서 응답을 닫기 전에 처리한다.

결과는 이벤트(dict)로 하나씩 내보낸다. show_panel 이 꺼져 있으면(production) 개발용 이벤트는 아예 만들지 않는다.
"""
from datetime import timedelta

from app import memory, prompts, tracing, when
from app.logs import log
from app.persona import DEFAULT_CHARACTER, build_persona
from app.router import choose
from app.safety import CRISIS_REPLY, is_crisis
from app.tools import TOOLS, Context, run_tool

GREETING_GAP = timedelta(hours=6)  # 마지막 대화 뒤 이만큼 지나면 앱을 열 때 먼저 말을 건다


def system_prompt(character, now, location, memories, summary, tool_lines=(), clarify=False):
    parts = [build_persona(character),
             f"[지금] {when.label(now)} ({now.tzinfo}), 사용자 지역: {location}\n[달력]\n{when.calendar_hint(now)}"]
    block = memory.memory_block(memories, summary)
    if block:
        parts.append(block)
    if tool_lines:
        parts.append("[도구 결과]\n" + "\n".join(f"- {line}" for line in tool_lines))
    if clarify:
        parts.append("[되묻기]\n사용자가 무엇을 원하는지 확실하지 않다. 짧게 되물어서 확인한다.")
    return "\n\n".join(parts)


def run_turn(message, uid, llm, store, show_panel):
    """한 턴을 Langfuse 트레이스 chat-turn 하나로 감싼다. 중간에 끊겨도(오류, 연결 종료) 트레이스는 닫는다."""
    trace = tracing.start_trace("chat-turn", user_id=uid, input=message)
    try:
        yield from _turn(message, uid, llm, store, show_panel, trace)
    except Exception as error:
        trace.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        trace.end()


def _turn(message, uid, llm, store, show_panel, trace):
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    memories, summary, recent = memory.build_context(store, uid)
    history = [{"role": m["role"], "content": m["content"]} for m in recent]
    store.add_message(uid, "user", message)

    # ① 위기 표현
    crisis = is_crisis(message)
    trace.set_trace(metadata={"safety": crisis}, tags=["안전 응답"] if crisis else None)
    trace.start_observation(name="safety", input=message, output={"crisis": crisis}).end()
    if crisis:
        guards = ["위기 표현이 있어 캐릭터 설정과 상관없이 정해진 안전 응답을 보냈습니다."]
        if show_panel:
            yield {"type": "turn", "tools": [], "confidence": None, "reason": "", "decided_by": "rule",
                   "action": "safety", "guards": guards}
        yield {"type": "delta", "text": CRISIS_REPLY}
        saved = store.add_message(uid, "assistant", CRISIS_REPLY,
                                  {"action": "safety", "guards": guards, **tracing.trace_meta(trace)})
        log("WARNING", "위기 표현 안전 응답")
        trace.update(output=CRISIS_REPLY)
        yield {"type": "done", "message_id": saved["id"]}
        return

    # ② 도구 선택. 모델이 고르면 그 호출의 모델, 입력, 출력, 토큰 수가 이 generation 에 들어간다.
    prompt = prompts.resolve_router(user_id=uid) if getattr(llm, "can_reason", False) else None
    prompt_fields = {"prompt": prompt.prompt} if prompt is not None and prompt.prompt is not None else {}
    if prompt is not None:
        trace.set_trace(metadata=prompt.metadata)
    gen = trace.start_observation(name="choose-tools", as_type="generation", model=tracing.model_name(llm),
                                  input=message, **prompt_fields)
    try:
        choice = choose(message, history, now, settings["location"],
                        tracing.TracedLLM(llm, trace, "choose-tools", gen=gen), prompt=prompt)
        gen.update(metadata={"tools": [t["name"] for t in choice.tools], "confidence": choice.confidence,
                             "decided_by": choice.decided_by, "action": choice.action, "guards": choice.guards,
                             **(prompt.metadata if prompt is not None else {})})
    finally:
        gen.end()
    # 고른 도구와 확신도를 트레이스 속성으로 더한다(이 뒤의 tool, reply, memory-update 에 붙는다)
    names = [t["name"] for t in choice.tools]
    trace.set_trace(tags=names, metadata={"tools": ",".join(names) or "none", "confidence": choice.confidence})
    if show_panel:
        yield {"type": "turn", "tools": [{"name": t["name"], "label": TOOLS[t["name"]]["label"], "args": t["args"]}
                                         for t in choice.tools],
               "confidence": choice.confidence, "reason": choice.reason, "decided_by": choice.decided_by,
               "action": choice.action, "guards": choice.guards}

    # ③ 도구 실행
    ctx = Context(store, uid, settings["location"], settings["timezone"])
    results = []
    for t in choice.tools:
        span = trace.start_observation(name=f"tool:{t['name']}", input=t["args"])
        try:
            r = run_tool(t["name"], t["args"], ctx)
            span.update(output=r.summary, metadata={"ok": r.ok}, **({} if r.ok else {"level": "WARNING"}))
        finally:
            span.end()
        results.append(r)
    for r in results:
        if show_panel:
            yield {"type": "tool", "name": r.name, "label": TOOLS[r.name]["label"], "ok": r.ok,
                   "summary": r.summary, "data": r.data}
        if r.ok and r.name in ("create_reminder", "cancel_reminder"):
            yield {"type": "reminder", "action": r.name, "summary": r.summary}

    # ④ 답 생성
    system = system_prompt(character, now, settings["location"], memories, summary,
                           [r.summary for r in results], clarify=choice.action == "clarify")
    if show_panel:
        yield {"type": "context", "memories": [m["text"] for m in memories],
               "summary": summary["text"] if summary else None, "recent_messages": len(history)}
    reply = ""
    gen = trace.start_observation(name="reply", as_type="generation", model=tracing.model_name(llm))
    try:
        traced = tracing.TracedLLM(llm, trace, "reply", gen=gen)
        for chunk in traced.chat_stream([{"role": "system", "content": system}, *history, {"role": "user", "content": message}]):
            reply += chunk
            yield {"type": "delta", "text": chunk}
    finally:
        gen.end()
    meta = {"tools": [t["name"] for t in choice.tools], "confidence": choice.confidence,
            "action": choice.action, "guards": choice.guards, **tracing.trace_meta(trace)}
    saved = store.add_message(uid, "assistant", reply, meta)

    # ⑤ 기억 정리
    yield {"type": "memory_start"}
    gen = trace.start_observation(name="memory-update", as_type="generation", model=tracing.model_name(llm))
    try:
        changes = memory.update_memories(store, uid, message, reply, now,
                                         tracing.TracedLLM(llm, trace, "memory-update", gen=gen))
        gen.update(metadata={key: len(value) for key, value in changes.items()})
    finally:
        gen.end()
    # 요약할 때만 모델을 부르므로, 부를 때만 memory-summary 가 생긴다
    memory.maybe_summarize(store, uid, tracing.TracedLLM(llm, trace, "memory-summary"))
    trace.update(output=reply)
    yield {"type": "memory", "added": [m["text"] for m in changes["added"]],
           "updated": [m["text"] for m in changes["updated"]], "removed": [m["text"] for m in changes["removed"]]}
    yield {"type": "done", "message_id": saved["id"]}


def greet(uid, llm, store):
    """앱을 열 때 먼저 말을 건다. 때가 된 약속이 있거나, 대화가 처음이거나, 오래 쉬었을 때만.

    약속은 '전달됨'으로 바꾸는 데 성공한 것만 전한다. 창을 두 개 열어도 같은 약속을 두 번 전하지 않는다.
    """
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    due = store.claim_due_reminders(uid, now)
    last = store.recent_messages(uid, 1)
    if not due and last and now - last[-1]["created_at"] < GREETING_GAP:
        return None

    memories, summary, _ = memory.build_context(store, uid)
    lines = [f"약속 알림: '{r['text']}' ({when.label(r['due_at'].astimezone(now.tzinfo))} 예정이었음)" for r in due]
    system = system_prompt(character, now, settings["location"], memories, summary, lines)
    guide = ["사용자가 방금 앱을 열었다. 네가 먼저 1~2문장으로 말을 건다."]
    guide.append("[도구 결과]의 약속 알림을 꼭 전한다." if due else "전할 약속은 없다. 약속이나 알림 이야기를 꺼내지 않는다.")
    guide.append("기억 메모에 오늘이거나 이미 지난 일정이 있으면 어땠는지 물어본다.")
    if not last:
        guide.append("처음 만난 사이다. 이름을 넣어 짧게 자기소개를 한다.")
    system += "\n\n[먼저 말 걸기]\n" + " ".join(guide)
    # 먼저 말을 걸 때만 트레이스 greeting 을 남긴다. 모델 호출 하나라 트레이스 자체가 generation 이다.
    trace = tracing.start_trace("greeting", as_type="generation", user_id=uid, model=tracing.model_name(llm))
    try:
        text = tracing.TracedLLM(llm, None, "greeting", gen=trace).complete_text(
            [{"role": "system", "content": system}, {"role": "user", "content": "(앱을 열었다. 먼저 말을 걸어 줘)"}])
        trace.update(metadata={"reminders": len(due), "first_meeting": not last})
    finally:
        trace.end()
    saved = store.add_message(uid, "assistant", text, {"action": "greeting", "reminders": [r["id"] for r in due],
                                                       **tracing.trace_meta(trace)})
    log("INFO", "먼저 말 걸기", reminders=len(due))
    return {"id": saved["id"], "text": text, "reminders": [r["text"] for r in due]}
