"""router 프롬프트 조회. 외부 쓰기는 하지 않고, 실패하면 코드 원문을 쓴다.

SDK 5.3.0 get_prompt/compile 및 generation(prompt=...) 계약을 사용한다.
근거: https://langfuse.com/docs/prompt-management/get-started
      https://langfuse.com/docs/prompt-management/features/link-to-traces
"""
import hashlib
import os
from dataclasses import dataclass

from app import tracing
from app.logs import log
from app.router import TOOLS, router_prompt


@dataclass(frozen=True)
class ResolvedPrompt:
    text: str
    prompt: object = None
    label: str = None
    ab_variant: str = None

    @property
    def metadata(self):
        data = {"prompt_source": "langfuse" if self.prompt is not None else "code"}
        if self.label is not None:
            data["prompt_label"] = self.label
        if self.ab_variant is not None:
            data["ab_variant"] = self.ab_variant
        return data


def router_template():
    """도구 목록 자리만 변수로 바꾼 v1. 나머지 문장은 router_prompt와 같다."""
    return router_prompt("{{tools}}")


def ab_variant(user_id):
    """내장 hash와 달리 프로세스가 바뀌어도 같은 ID는 같은 그룹이다."""
    bucket = int.from_bytes(hashlib.sha256(str(user_id).encode("utf-8")).digest(), "big") % 100
    return "a" if bucket < 50 else "b"


def resolve_router(*, label=None, user_id=None, client=None):
    """명시 label은 평가용이며 A/B보다 우선한다. 키/계측이 없으면 즉시 코드 원문.

    첫 조회는 라벨당 최대 2초·재시도 0회, 이후 SDK 캐시는 60초다.
    A/B 라벨을 못 가져오면 production을 한 번 시도하고 코드로 돌아온다.
    """
    variant = None
    if label is None:
        label = "production" if os.environ.get("ENV", "").strip().lower() == "production" else "staging"
        if os.environ.get("AB_TEST", "").strip().lower() == "on" and user_id is not None:
            variant = ab_variant(user_id)
            label = f"prod-{variant}"
    client = client if client is not None else tracing._client
    if client is None:
        return ResolvedPrompt(router_prompt(), ab_variant=variant)
    labels = [label, "production"] if variant is not None else [label]
    tools = "\n".join(f"- {name}: {tool['desc']}. 인자 {tool['args']}" for name, tool in TOOLS.items())
    for chosen_label in labels:
        try:
            prompt = client.get_prompt("router", label=chosen_label, type="text",
                                       cache_ttl_seconds=60, max_retries=0, fetch_timeout_seconds=2)
            if getattr(prompt, "is_fallback", False):
                continue
            text = prompt.compile(tools=tools)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("router prompt must be nonempty text")
            return ResolvedPrompt(text, prompt, chosen_label, variant)
        except Exception as error:
            log("WARNING", "router 프롬프트 조회 실패", error=type(error).__name__)
    return ResolvedPrompt(router_prompt(), ab_variant=variant)
