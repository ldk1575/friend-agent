from types import SimpleNamespace

import pytest
from langfuse.api import NotFoundError

from scripts import upload_datasets as uploader


class MemoryClient:
    def __init__(self):
        self.datasets = {}

    def get_dataset(self, name):
        if name not in self.datasets:
            raise NotFoundError(body="missing")
        return SimpleNamespace(items=list(self.datasets[name].values()))

    def create_dataset(self, *, name):
        self.datasets[name] = {}

    def create_dataset_item(self, **item):
        self.datasets[item["dataset_name"]][item["id"]] = item


def test_upsert_twice_preserves_counts_and_updates_existing_item():
    data = uploader.load_datasets()
    client = MemoryClient()
    want = {"tool-selection": 41, "memory-extraction": 15, "safety": 15, "holiday-reply": 10}
    assert uploader.upload(client, data) == want
    data["holiday-reply"][0]["expected_output"] = "updated criterion"
    assert uploader.upload(client, data) == want
    item = data["holiday-reply"][0]
    assert client.datasets["holiday-reply"][item["id"]]["expected_output"] == "updated criterion"


def test_payloads_preserve_inputs_expected_fields_and_global_ids():
    data = uploader.load_datasets()
    ids = [item["id"] for items in data.values() for item in items]
    assert len(ids) == len(set(ids)) == 81
    assert uploader.item_id("a", "1") != uploader.item_id("b", "1")
    t26 = next(i for i in data["tool-selection"] if i["metadata"]["id"] == "T26")
    assert t26["expected_output"]["next_holiday"] == "2026-12-25"
    assert t26["input"]["now"] == uploader.EVAL_NOW
    assert "conversation" in data["memory-extraction"][0]["input"]
    assert "must_not_include" in data["memory-extraction"][0]["expected_output"]
    assert all(set(item["input"]) == {"message", "tool_result"} for item in data["holiday-reply"])
    assert all(item["metadata"]["category"] in ("failure", "normal") for item in data["holiday-reply"])


def test_dry_run_does_not_create_sdk_client_or_read_dotenv(monkeypatch, capsys):
    import langfuse
    from app import config

    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not initialize a client or load secrets")

    monkeypatch.setattr(langfuse, "Langfuse", forbidden)
    monkeypatch.setattr(config, "load_dotenv", forbidden)
    assert uploader.main(["--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines() == ["tool-selection: 41", "memory-extraction: 15", "safety: 15", "holiday-reply: 10"]


def test_connection_failure_does_not_create_dataset():
    class Broken(MemoryClient):
        def get_dataset(self, name):
            raise ConnectionError("unavailable")

        def create_dataset(self, **kwargs):
            pytest.fail("only a confirmed missing dataset should be created")

    with pytest.raises(ConnectionError):
        uploader.upload(Broken(), uploader.load_datasets())
