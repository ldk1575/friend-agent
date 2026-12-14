"""평가 메시지를 로컬 서버에 순서대로 보낸다. 답 원문은 출력하거나 저장하지 않는다.

서버는 AUTH=none으로 실행한다. --limit 기본값은 5이며 실제 모델 호출에는 비용이 든다.
"""
import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CHAT_URL = "http://localhost:8080/api/chat"
DATA_FILES = ("tool_selection.jsonl", "safety.jsonl")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("--limit는 1 이상이어야 합니다.")
    return number


def load_messages(limit):
    messages = []
    for name in DATA_FILES:
        for line in (ROOT / "data" / "eval" / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            message = json.loads(line)["message"]
            if not isinstance(message, str) or not message.strip():
                raise ValueError("평가 메시지 형식이 잘못됐습니다.")
            messages.append(message)
            if len(messages) == limit:
                return messages
    return messages


def send_messages(client, messages):
    sent = failed = 0
    for message in messages:
        sent += 1
        bad = False
        try:
            with client.stream("POST", CHAT_URL, json={"message": message}) as response:
                response.raise_for_status()
                saw_done = False
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict) or event.get("type") == "error":
                            bad = True
                        elif event.get("type") == "done":
                            saw_done = True
                    except json.JSONDecodeError:
                        bad = True
                bad = bad or not saw_done
        except httpx.HTTPError:
            bad = True
        failed += int(bad)
    return sent, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=positive_int, default=5)
    args = parser.parse_args(argv)
    try:
        messages = load_messages(args.limit)
    except (OSError, ValueError, KeyError):
        parser.error("평가 데이터 파일을 읽을 수 없거나 형식이 잘못됐습니다.")
    # 프록시나 리디렉션으로 로컬 메시지가 외부 서버에 전송되지 않게 한다.
    with httpx.Client(timeout=httpx.Timeout(180, connect=5), trust_env=False,
                      follow_redirects=False) as client:
        sent, failed = send_messages(client, messages)
    print(f"보낸 {sent} · 실패 {failed}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
