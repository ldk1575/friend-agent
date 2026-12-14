"""평가 경계 조건과 설치 SDK 계약을 외부 호출 없이 검증한다."""
import inspect
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from langfuse import Langfuse
from langfuse._client.datasets import DatasetClient

from app import prompts
from scripts import eval_tools


@pytest.mark.parametrize("args, passed", [
    ({"from": "2026-10-12", "to": "2026-10-31"}, False),
    ({"from": "2026-12-25", "to": "2026-12-25"}, True),
    ({"from": "invalid", "to": "2026-12-31"}, False),
    ({}, True),
])
def test_next_holiday_must_be_inside_query_interval(args, passed):
    expected = {"expected_tools": ["get_holidays"], "optional_tools": [],
                "expected_args": {}, "next_holiday": "2026-12-25"}
    tools_ok, args_ok, wrong = eval_tools.grade(expected, [{"name": "get_holidays", "args": args}])
    assert tools_ok
    assert args_ok is passed
    assert bool(wrong) is not passed


def test_labeled_experiment_uses_sdk_contract_prompt_and_dataset_metadata(monkeypatch, capsys, tmp_path):
    remote = SimpleNamespace(version=2)
    resolved = prompts.ResolvedPrompt("selected router", remote, "staging")
    monkeypatch.setattr(prompts, "resolve_router", lambda **kwargs: resolved)
    calls = []
    updates = []
    inputs = {"message": "synthetic", "history": [], "now": eval_tools.NOW.isoformat(), "location": "서울"}
    item = SimpleNamespace(input=inputs, metadata={"id": "T26"}, expected_output={
        "expected_tools": ["get_holidays"], "optional_tools": [], "expected_args": {},
        "next_holiday": "2026-12-25"})

    class Dataset:
        items = [item]

        def run_experiment(self, **kwargs):
            inspect.signature(DatasetClient.run_experiment).bind(self, **kwargs)
            assert kwargs["name"] == kwargs["run_name"] == "router-v2-test"
            assert kwargs["max_concurrency"] == 1
            assert kwargs["metadata"] == {"prompt_label": "staging", "prompt_version": 2}
            output = kwargs["task"](item=item)
            scores = kwargs["evaluators"][0](input=item.input, output=output,
                                               expected_output=item.expected_output, metadata=item.metadata)
            assert scores == [{"name": "tools_correct", "value": 1},
                              {"name": "tools_and_args_correct", "value": 0}]
            return SimpleNamespace(experiment_url="https://example.test/experiment",
                                   item_results=[SimpleNamespace(item=item, trace_id="trace-26")])

    class Client:
        def get_dataset(self, name):
            assert name == "tool-selection"
            return Dataset()

        @contextmanager
        def start_as_current_observation(self, **kwargs):
            inspect.signature(Langfuse.start_as_current_observation).bind(self, **kwargs)
            calls.append(kwargs)
            yield SimpleNamespace(update=lambda **fields: updates.append(fields))

    class Model:
        model = "fake-model"

        def complete_json(self, system, user, usage=None):
            assert system == "selected router"
            assert inputs["now"] in user
            return {"tools": [{"name": "get_holidays", "args": {
                "from": "2026-10-12", "to": "2026-10-31"}}], "confidence": 1}

    target = tmp_path / "result.json"
    records = eval_tools.run_labeled(Client(), "staging", "router-v2-test", Model(), target)
    assert records[0]["id"] == "T26" and not records[0]["args_ok"]
    assert calls[0]["prompt"] is remote
    assert any("output" in update for update in updates)
    report = json.loads(capsys.readouterr().out)
    assert report["failed_ids"] == ["T26"]
    assert report["count"] == 1
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["dataset_count"] == saved["count"] == 1
    assert saved["prompt_version"] == 2
    assert saved["items"][0]["trace_id"] == "trace-26"
    assert saved["items"][0]["actual_tools"][0]["name"] == "get_holidays"
    assert saved["items"][0]["expected"] == item.expected_output
    assert inputs["message"] not in target.read_text(encoding="utf-8")
    assert "actual_tools" not in report and "items" not in report


def test_output_without_label_is_rejected_before_model_initialization(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid output arguments must not initialize a model")

    monkeypatch.setattr(eval_tools, "make_llm", forbidden)
    with pytest.raises(SystemExit) as error:
        eval_tools.main(["--rule", "--output", str(tmp_path / "invalid.json")])
    assert error.value.code == 2
