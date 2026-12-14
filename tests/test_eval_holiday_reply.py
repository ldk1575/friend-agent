"""holiday-reply runner의 SDK 연결·실패 경계. 유료 호출 없음."""
import json
from types import SimpleNamespace

import pytest

from scripts import eval_holiday_reply as run


class Prompt:
    def __init__(self, messages, version=1):
        self.prompt, self.version, self.is_fallback = messages, version, False

    def compile(self, **values):
        messages = []
        for message in self.prompt:
            text = message["content"]
            for name, value in values.items():
                text = text.replace("{{" + name + "}}", value)
            messages.append({**message, "content": text})
        return messages


def items():
    rows = [json.loads(line) for line in (run.ROOT / "data/eval/holiday_reply.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [SimpleNamespace(input={k: row[k] for k in ("message", "tool_result")},
                            expected_output=row["expected_output"], metadata={"id": row["id"]}) for row in rows]


class Client:
    def __init__(self, existing=False):
        self.existing, self.created = existing, []
        self.api = SimpleNamespace(prompts=SimpleNamespace(list=self.list))

    def list(self, **kwargs):
        return SimpleNamespace(data=[SimpleNamespace(versions=[1])] if self.existing else [])

    def get_prompt(self, name, **kwargs):
        assert kwargs["version"] == 1 and kwargs["type"] == "chat"
        return Prompt(run.PROMPTS[name])

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return Prompt(kwargs["prompt"])


def test_dry_run_only_has_counts_and_hashes(capsys):
    assert run.main(["--dry-run"]) == 0
    text = capsys.readouterr().out
    assert json.loads(text)["count"] == 10
    assert "{{message}}" not in text and "크리스마스" not in text


def test_existing_exact_v1_is_reused_without_writes():
    client = Client(existing=True)
    resolved = run.ensure_prompts(client)
    assert set(resolved) == set(run.PROMPTS)
    assert client.created == []


def test_existing_newer_version_blocks_all_creates():
    client = Client()
    count = 0

    def lookup(**kwargs):
        nonlocal count
        count += 1
        return SimpleNamespace(data=[] if count == 1 else [SimpleNamespace(versions=[1, 2])])

    client.api.prompts.list = lookup
    with pytest.raises(ValueError):
        run.ensure_prompts(client)
    assert client.created == []


def test_existing_different_text_is_not_overwritten():
    client = Client(existing=True)
    client.get_prompt = lambda *args, **kwargs: Prompt([{"role": "user", "content": "different"}])
    with pytest.raises(ValueError):
        run.ensure_prompts(client)
    assert client.created == []


def test_new_prompts_keep_source_and_have_no_production_labels():
    client = Client()
    run.ensure_prompts(client)
    assert [entry["prompt"] for entry in client.created] == list(run.PROMPTS.values())
    assert all(entry["type"] == "chat" and entry["labels"] == [] for entry in client.created)
    rubric = run.JUDGE_MESSAGES[0]["content"]
    assert "통과 조건이 연휴를 말하라고 하면" in rubric
    assert "4. 통과 조건에 없는 내용은 판정하지 않는다." in rubric


def test_wrong_dataset_count_or_duplicate_id_stops():
    data = items()
    with pytest.raises(ValueError):
        run.validate_items(data[:-1])
    data[-1].metadata = {"id": "H01"}
    with pytest.raises(ValueError):
        run.validate_items(data)


class Dataset:
    def __init__(self):
        self.items, self.scores = items(), []

    def run_experiment(self, **kwargs):
        assert kwargs["max_concurrency"] == 1
        assert kwargs["run_name"] == "reply-v1-1"
        results = []
        for item in self.items:
            answer = kwargs["task"](item=item)
            evaluations = [kwargs["evaluators"][0](input=item.input, output=answer,
                           expected_output=item.expected_output, metadata=item.metadata)]
            self.scores += evaluations
            results.append(SimpleNamespace(item=item, trace_id="answer-trace", evaluations=evaluations))
        return SimpleNamespace(item_results=results)


def test_runner_records_boolean_scores_and_omits_answer_text(monkeypatch):
    client, dataset = Client(existing=True), Dataset()
    client.get_dataset = lambda name: dataset
    calls = []

    def generate(client, llm, model, prompt, variables, *, judge=False):
        calls.append(judge)
        if judge:
            passed = variables["ground_truth"] != dataset.items[0].expected_output
            return json.dumps({"passed": passed, "reasoning": '판정 이유 "RAW ANSWER"'}), "judge-trace"
        return "RAW ANSWER", "answer-trace"

    monkeypatch.setattr(run, "generate", generate)
    result = run.run_experiment(client, object(), "gpt-4o-mini", "reply-v1-1")
    assert result["complete"] and len(result["items"]) == 10
    assert calls == [False, True] * 10
    assert len(dataset.scores) == 10
    assert all(score.name == "holiday-reply-judge" and score.data_type == "BOOLEAN" for score in dataset.scores)
    assert result["items"][8]["id"] == "H09" and result["items"][8]["passed"]
    assert "RAW ANSWER" not in json.dumps(result)
    assert result["items"][0]["failure_reason"]
    assert all(item["trace_id"] == "answer-trace" and item["judge_trace_id"] == "judge-trace" for item in result["items"])


def test_generate_uses_strict_schema_and_rejects_incomplete_response():
    class Observation:
        trace_id = "trace"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, **kwargs):
            pass

    requests = []
    response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="secret", refusal=None))],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=4))

    def create(**kwargs):
        requests.append(kwargs)
        return response

    client = SimpleNamespace(start_as_current_observation=lambda **kwargs: Observation())
    llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(RuntimeError, match="holiday 모델 호출 실패"):
        run.generate(client, llm, "gpt-4o-mini", Prompt(run.JUDGE_MESSAGES),
                     {"input": "input", "output": "answer", "ground_truth": "condition"}, judge=True)
    assert requests[0]["response_format"]["json_schema"]["strict"] is True
    assert "secret" not in str(requests)
