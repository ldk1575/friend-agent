"""프롬프트 등록 안전 경계. 실제 Langfuse에 쓰지 않는다."""
import json
from types import SimpleNamespace

import pytest

from app.prompts import router_template
from scripts import setup_router_prompts as setup


class Client:
    def __init__(self, existing=()):
        self.created = []
        self.existing = existing
        self.api = SimpleNamespace(prompts=SimpleNamespace(list=self.list))

    def list(self, **kwargs):
        assert json.loads(kwargs["filter"]) == [
            {"type": "string", "column": "name", "operator": "=", "value": "router"}]
        return SimpleNamespace(data=self.existing)

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(version=len(self.created))


def test_default_and_dry_run_do_not_initialize_client(monkeypatch, capsys):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret-never-print")
    for args in ([], ["--dry-run"]):
        assert setup.main(args) == 0
        text = capsys.readouterr().out
        body = json.loads(text)
        assert body["mode"] == "dry-run"
        assert "test-secret" not in text and "confidence" not in text
        assert [row["planned_version"] for row in body["plan"]] == [1, 2]


def test_v2_changes_only_two_rules_before_confidence():
    v1, v2 = setup.build_plan()
    assert v1["text"] == router_template()
    assert v2["text"].replace("\n".join(setup.V2_RULES) + "\n", "", 1) == v1["text"]
    assert "\n".join((*setup.V2_RULES, setup.CONFIDENCE)) in v2["text"]


def test_existing_router_stops_without_writes():
    existing = SimpleNamespace(name="router", versions=[1, 2], labels=["production", "latest"])
    client = Client([existing])
    with pytest.raises(setup.ExistingRouterError) as error:
        setup.apply_plan(client, setup.build_plan())
    assert error.value.metadata == [{"name": "router", "versions": [1, 2], "labels": ["production", "latest"]}]
    assert client.created == []


def test_new_router_has_only_production_v1_and_staging_v2():
    client = Client()
    records = setup.apply_plan(client, setup.build_plan())
    assert [record["created_version"] for record in records] == [1, 2]
    assert [entry["labels"] for entry in client.created] == [["production"], ["staging"]]
    assert all(entry["name"] == "router" and entry["type"] == "text" for entry in client.created)


def test_failed_preflight_never_creates():
    client = Client()

    def fail(**kwargs):
        raise TimeoutError()

    client.api.prompts.list = fail
    with pytest.raises(TimeoutError):
        setup.apply_plan(client, setup.build_plan())
    assert client.created == []
