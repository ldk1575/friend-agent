"""router v1/v2 등록 계획. 기본은 읽기 전용 --dry-run, --apply만 외부에 쓴다.

SDK 5.3.0 api.prompts.list(filter=...) / create_prompt 계약:
https://langfuse.com/docs/prompt-management/get-started
https://api.reference.langfuse.com/#tag/prompts
v2 출처: 2026-12-14 학습자료 27~28쪽 'router 버전 2 예시'.
저장 원문 scratchpad/node/dump.txt 및 lecture.html 276~277행과 대조했다.
"""
import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prompts import router_template

V2_RULES = (
    "- get_holidays 는 '12월', '설날'처럼 기간을 말할 때만 from, to 를 채운다. '다음 공휴일', '남은 빨간 날'처럼 기간이 없으면 인자를 비워 둔다.",
    "- '시험 전날', '출발 이틀 전'처럼 어떤 날을 기준으로 앞뒤를 말하면, 먼저 [달력]에서 기준이 되는 날의 날짜를 찾고 거기서 날짜를 빼거나 더한다.",
)
CONFIDENCE = "- confidence 는 고른 결과가 맞을 확신을 0과 1 사이 숫자로 쓴다."


class ExistingRouterError(Exception):
    def __init__(self, metadata):
        self.metadata = metadata
        super().__init__("기존 router가 있어 등록하지 않았습니다.")


def build_plan():
    v1 = router_template()
    if v1.splitlines().count(CONFIDENCE) != 1:
        raise ValueError("v1 confidence 규칙 위치가 바뀌었습니다.")
    v2 = v1.replace(CONFIDENCE, "\n".join((*V2_RULES, CONFIDENCE)), 1)
    return [
        {"version": 1, "labels": ["production"], "text": v1},
        {"version": 2, "labels": ["staging"], "text": v2},
    ]


def summary(version):
    return {"planned_version": version["version"], "labels": version["labels"],
            "characters": len(version["text"]),
            "sha256": hashlib.sha256(version["text"].encode("utf-8")).hexdigest()}


def apply_plan(client, plan, on_created=None):
    # name의 부분일치 검색 대신 정확 일치 필터. 조회 실패도 쓰기로 넘어가지 않는다.
    existing = client.api.prompts.list(
        filter=json.dumps([{"type": "string", "column": "name", "operator": "=", "value": "router"}]),
        limit=100, request_options={"timeout_in_seconds": 10, "max_retries": 0})
    if existing.data:
        metadata = [{"name": item.name, "versions": item.versions, "labels": item.labels}
                    for item in existing.data]
        raise ExistingRouterError(metadata)
    created = []
    for version in plan:
        result = client.create_prompt(name="router", type="text", prompt=version["text"],
                                      labels=version["labels"],
                                      commit_message=f"2026-12-14 Langfuse lesson router v{version['version']}")
        record = {**summary(version), "created_version": result.version}
        created.append(record)
        if on_created is not None:
            on_created(record)
        if result.version != version["version"]:
            raise RuntimeError("예상 버전이 달라 추가 등록을 중단했습니다.")
    return created


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    plan = build_plan()
    if not args.apply:
        print(json.dumps({"mode": "dry-run", "name": "router", "plan": [summary(v) for v in plan]},
                         ensure_ascii=False))
        return 0
    from app.config import load_dotenv
    from langfuse import Langfuse

    load_dotenv(ROOT / ".env")
    if not all(os.environ.get(key, "").strip() for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
        print("Langfuse 키 설정이 필요합니다. 값은 출력하지 않습니다.", file=sys.stderr)
        return 1
    for name in ("langfuse", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    client = None
    try:
        client = Langfuse(timeout=10)
        apply_plan(client, plan, on_created=lambda record: print(json.dumps(record, ensure_ascii=False), flush=True))
    except ExistingRouterError as error:
        print(json.dumps({"status": "existing-router-stop", "current": error.metadata}, ensure_ascii=False))
        return 2
    except Exception:
        # SDK 예외 문자열에는 요청 내용이 들어갈 수 있어 출력하지 않는다.
        print("등록이 중단됐습니다. 앞서 출력된 created_version과 원격 상태를 확인하세요. 자동 재시도하지 않습니다.",
              file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
