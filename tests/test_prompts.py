"""실제 Langfuse/모델 호출 없이 프롬프트 선택과 실패 대체를 확인한다."""
import os
import subprocess
import sys
from types import SimpleNamespace

from app import prompts, tracing
from app.router import router_prompt


class Client:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def get_prompt(self, name, **kwargs):
        self.calls.append((name, kwargs))
        result = self.responses[kwargs["label"]]
        if isinstance(result, Exception):
            raise result
        return result


def prompt(text="remote {{tools}}"):
    return SimpleNamespace(compile=lambda **values: text.replace("{{tools}}", values["tools"]),
                           is_fallback=False, name="router", version=1)


def test_no_client_uses_exact_code_text(monkeypatch):
    monkeypatch.setattr(tracing, "_client", None)
    resolved = prompts.resolve_router()
    assert resolved.text == router_prompt()
    assert resolved.prompt is None
    assert resolved.metadata == {"prompt_source": "code"}


def test_v1_template_compiles_to_exact_code_text():
    client = Client({"staging": prompt(prompts.router_template())})
    assert prompts.resolve_router(client=client).text == router_prompt()
    assert prompts.router_template().count("{{tools}}") == 1


def test_environment_labels_and_explicit_evaluation_label(monkeypatch):
    for env, expected in (("production", "production"), ("staging", "staging"), ("local", "staging")):
        monkeypatch.setenv("ENV", env)
        monkeypatch.setenv("AB_TEST", "off")
        client = Client({expected: prompt()})
        resolved = prompts.resolve_router(user_id="u", client=client)
        assert resolved.label == expected
        assert resolved.ab_variant is None
        assert client.calls[0][1]["max_retries"] == 0
        assert client.calls[0][1]["fetch_timeout_seconds"] == 2
    monkeypatch.setenv("AB_TEST", "on")
    client = Client({"experiment-v2": prompt()})
    assert prompts.resolve_router(label="experiment-v2", user_id="u", client=client).ab_variant is None
    assert client.calls[0][1]["label"] == "experiment-v2"


def test_ab_unavailable_uses_production_then_code(monkeypatch):
    monkeypatch.setenv("AB_TEST", "on")
    variant = prompts.ab_variant("stable-user")
    production = prompt("production")
    client = Client({f"prod-{variant}": OSError(), "production": production})
    resolved = prompts.resolve_router(user_id="stable-user", client=client)
    assert resolved.text == "production" and resolved.prompt is production
    assert resolved.label == "production" and resolved.ab_variant == variant
    assert [kwargs["label"] for _, kwargs in client.calls] == [f"prod-{variant}", "production"]
    client.responses["production"] = TimeoutError()
    resolved = prompts.resolve_router(user_id="stable-user", client=client)
    assert resolved.text == router_prompt() and resolved.prompt is None


def test_invalid_compilation_uses_code():
    client = Client({"staging": SimpleNamespace(compile=lambda **_: [], is_fallback=False)})
    assert prompts.resolve_router(label="staging", client=client).text == router_prompt()


def test_hash_groups_survive_separate_processes():
    ids = [f"synthetic-user-{i}" for i in range(20)]
    expected = [prompts.ab_variant(uid) for uid in ids]
    assert set(expected) == {"a", "b"}
    command = "from app.prompts import ab_variant; print(''.join(ab_variant(f'synthetic-user-{i}') for i in range(20)))"
    for seed in ("1", "999"):
        actual = subprocess.check_output([sys.executable, "-c", command],
                                         env={**os.environ, "PYTHONHASHSEED": seed}, text=True).strip()
        assert actual == "".join(expected)


def test_agent_links_router_generation_and_crisis_bypasses_ab(monkeypatch):
    from app import agent
    from app.llm import FakeLLM
    from app.main import store

    class Observation:
        trace_id = None

        def __init__(self, name="turn", **fields):
            self.name, self.fields, self.children = name, fields, []
            self.metadata = {}

        def start_observation(self, **fields):
            child = Observation(**fields)
            self.children.append(child)
            return child

        def update(self, **fields):
            self.fields.update(fields)

        def set_trace(self, metadata=None, **fields):
            self.metadata.update(metadata or {})

        def end(self, **fields):
            pass

    class Model(FakeLLM):
        can_reason = True

        def complete_json(self, system, user, usage=None):
            assert system == "selected router"
            return {"tools": [], "confidence": 1}

    calls = []
    selected = prompts.ResolvedPrompt("selected router", prompt(), "prod-a", "a")

    def resolve(**kwargs):
        calls.append(kwargs)
        return selected

    monkeypatch.setattr(prompts, "resolve_router", resolve)
    monkeypatch.setattr(agent.memory, "update_memories",
                        lambda *args, **kwargs: {"added": [], "updated": [], "removed": []})
    monkeypatch.setattr(agent.memory, "maybe_summarize", lambda *args, **kwargs: None)
    turn = Observation()
    monkeypatch.setattr(tracing, "start_trace", lambda *args, **kwargs: turn)
    list(agent.run_turn("안녕", "prompt-user", Model(delay=0), store, False))
    generation = next(child for child in turn.children if child.name == "choose-tools")
    assert generation.fields["prompt"] is selected.prompt
    assert generation.fields["metadata"]["ab_variant"] == "a"
    assert turn.metadata["ab_variant"] == "a"
    assert calls == [{"user_id": "prompt-user"}]

    calls.clear()
    turn = Observation()
    list(agent.run_turn("요즘 너무 죽고 싶어", "crisis-prompt-user", Model(delay=0), store, False))
    assert calls == []
    assert [child.name for child in turn.children] == ["safety"]
