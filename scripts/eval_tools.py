"""도구 선택 평가. data/eval/tool_selection.jsonl 의 메시지마다 고른 도구와 핵심 인자가 정답과 맞는지 센다.

실행:
  python scripts/eval_tools.py            # .env 의 LLM 으로 모델 선택기를 평가 (호출 41번, 비용 발생)
  python scripts/eval_tools.py --rule     # 키워드 규칙 선택기를 평가 (비용 없음)

정답의 날짜와 시각은 '2026-10-12(월) 14:00 한국 시간'을 지금으로 보고 만들었다. 평가도 그 시각을 지금으로 쓴다.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.router import model_choose, rule_choose  # noqa: E402

NOW = datetime.fromisoformat("2026-10-12T14:00:00+09:00")
LOCATION = "서울"


def args_match(expected, actual, now=NOW):
    """정답에 적힌 인자만 비교한다. due_at 은 분 단위까지 같은 시각이면 맞다."""
    wrong = []
    for key, want in expected.items():
        got = actual.get(key)
        if key == "due_at":
            try:
                same = datetime.fromisoformat(str(got)).replace(tzinfo=None, second=0) == datetime.fromisoformat(want)
            except ValueError:
                same = False
        elif key in ("from", "to"):
            same = str(got or "")[:7] == want[:7]   # 월까지만 비교
        elif key == "day":   # 정답은 '오늘로부터 며칠 뒤', 결과는 date(YYYY-MM-DD)
            try:
                same = (datetime.fromisoformat(str(actual.get("date"))).date() - now.date()).days == want
            except ValueError:
                same = False
            got = actual.get("date")
        else:
            same = want in str(got or "")
        if not same:
            wrong.append(f"{key}: 정답 {want}, 결과 {got}")
    return wrong


def grade(expected, tools, now=NOW):
    picked = {t["name"] for t in tools}
    required, optional = set(expected["expected_tools"]), set(expected["optional_tools"])
    tools_right = required <= picked <= required | optional
    wrong = []
    if tools_right:
        got = {t["name"]: t["args"] for t in tools}
        for name, wanted in expected["expected_args"].items():
            wrong += args_match(wanted, got.get(name, {}), now)
        if expected.get("next_holiday"):
            args = got.get("get_holidays", {})
            try:
                start = datetime.fromisoformat(args.get("from") or now.date().isoformat()).date()
                end = datetime.fromisoformat(args.get("to") or (now + timedelta(days=365)).date().isoformat()).date()
                if not start <= datetime.fromisoformat(expected["next_holiday"]).date() <= end:
                    wrong.append("next_holiday: 조회 기간에 다음 공휴일 없음")
            except (TypeError, ValueError):
                wrong.append("next_holiday: 조회 날짜 형식 오류")
    return tools_right, tools_right and not wrong, wrong


def run_labeled(client, label, run_name, llm, output_path=None):
    from app import tracing
    from app.prompts import resolve_router
    resolved = resolve_router(label=label, client=client)
    if resolved.prompt is None or resolved.label != label:
        raise ValueError("지정한 라벨을 가져오지 못해 실험을 중단합니다.")
    dataset = client.get_dataset("tool-selection")
    records = []

    def task(*, item, **kwargs):
        inputs = item.input
        now = datetime.fromisoformat(inputs["now"])
        with client.start_as_current_observation(name="choose-tools", as_type="generation",
                                                  model=llm.model, prompt=resolved.prompt) as gen:
            parent = tracing._Node(gen, {})
            choice = model_choose(inputs["message"], inputs.get("history", []), now,
                                  inputs.get("location", LOCATION),
                                  tracing.TracedLLM(llm, parent, "choose-tools", gen=parent), prompt=resolved)
        return {"tools": choice.tools, "confidence": choice.confidence}

    def evaluator(*, input, output, expected_output, metadata=None, **kwargs):
        tools_right, all_right, wrong = grade(expected_output, output["tools"],
                                             datetime.fromisoformat(input["now"]))
        records.append({"id": (metadata or {}).get("id"), "tools_ok": tools_right,
                        "args_ok": all_right, "wrong": wrong,
                        "actual_tools": output["tools"], "expected": expected_output})
        return [{"name": "tools_correct", "value": int(tools_right)},
                {"name": "tools_and_args_correct", "value": int(all_right)}]

    result = dataset.run_experiment(name=run_name, run_name=run_name, task=task,
                                    evaluators=[evaluator], max_concurrency=1,
                                    metadata={"prompt_label": label, "prompt_version": resolved.prompt.version})
    by_id = {record["id"]: record for record in records}
    for item_result in getattr(result, "item_results", []):
        record = by_id.get((item_result.item.metadata or {}).get("id"))
        if record is not None:
            record["trace_id"] = item_result.trace_id
    summary = {"run": run_name, "label": label, "model": llm.model,
               "prompt_version": resolved.prompt.version, "count": len(records),
               "dataset_count": len(dataset.items),
               "tools_ok": sum(r["tools_ok"] for r in records),
               "args_ok": sum(r["args_ok"] for r in records),
               "failed_ids": [r["id"] for r in records if not r["args_ok"]],
               "experiment_url": result.experiment_url}
    if output_path is not None:
        Path(output_path).write_text(json.dumps({**summary, "items": records}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    if len(records) != len(dataset.items):
        raise RuntimeError("일부 항목의 모델 호출 또는 평가가 실패했습니다.")
    print(json.dumps(summary, ensure_ascii=False))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path, help="라벨 평가의 원문 제외 JSON 결과 파일")
    args = parser.parse_args(argv)
    if args.rule and args.label:
        parser.error("--rule과 --label은 함께 사용할 수 없습니다.")
    if bool(args.label) != bool(args.run_name):
        parser.error("--label과 --run-name은 함께 지정하세요.")
    if args.output and not args.label:
        parser.error("--output은 --label 평가에서 사용합니다.")
    use_rule = args.rule
    llm = None if use_rule else make_llm(load_settings())
    if llm is not None and not llm.can_reason:
        print("LLM_PROVIDER=fake 에서는 모델 평가를 할 수 없습니다. --rule 로 실행하세요.")
        return 1

    if args.label:
        from app import tracing
        client = tracing.setup()
        if client is None:
            parser.error("라벨 평가에는 Langfuse 키가 필요합니다.")
        try:
            run_labeled(client, args.label, args.run_name, llm, args.output)
        finally:
            client.shutdown()
        return 0

    rows = [json.loads(line) for line in (ROOT / "data/eval/tool_selection.jsonl").read_text(encoding="utf-8").splitlines()]
    tool_ok = args_ok = 0
    failures = []
    for row in rows:
        if use_rule:
            choice = rule_choose(row["message"], NOW, LOCATION)
        else:
            choice = model_choose(row["message"], row["history"], NOW, LOCATION, llm)
        picked = {t["name"] for t in choice.tools}
        required, optional = set(row["expected_tools"]), set(row["optional_tools"])
        tools_right = required <= picked <= required | optional
        wrong = []
        if tools_right:
            tool_ok += 1
            got = {t["name"]: t["args"] for t in choice.tools}
            for name, expected in row["expected_args"].items():
                wrong += args_match(expected, got.get(name, {}))
            if not wrong:
                args_ok += 1
        if not tools_right or wrong:
            failures.append((row, sorted(picked), wrong, choice.confidence))

    n = len(rows)
    print(f"[{'키워드 규칙' if use_rule else '모델 ' + llm.model}] 도구 정답 {tool_ok}/{n}, 도구와 인자 모두 정답 {args_ok}/{n}")
    for row, picked, wrong, conf in failures:
        detail = "; ".join(wrong) if wrong else f"정답 {row['expected_tools'] or '도구 없음'}, 결과 {picked or '도구 없음'}"
        print(f"  {row['id']} {row['message']}  →  {detail}  (확신도 {conf:.2f})")


if __name__ == "__main__":
    raise SystemExit(main())
