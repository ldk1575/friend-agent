import json

import httpx
import pytest

from scripts import send_eval_messages as sender


def test_consumes_stream_before_next_request_and_keeps_local_url():
    consumed = []

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"type":"delta","text":"private answer"}\n'
            consumed.append(True)
            yield b'{"type":"done"}\n'

    def handle(request):
        assert str(request.url) == "http://localhost:8080/api/chat"
        assert len(consumed) == calls[0]
        assert json.loads(request.content)["message"] in ("one", "two")
        calls[0] += 1
        return httpx.Response(200, stream=Stream())

    calls = [0]
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert sender.send_messages(client, ["one", "two"]) == (2, 0)
    assert len(consumed) == 2


def test_counts_http_connection_and_stream_errors_without_answer_output(capsys):
    def handle(request):
        message = json.loads(request.content)["message"]
        if message == "http":
            return httpx.Response(401)
        if message == "connect":
            raise httpx.ConnectError("private detail", request=request)
        if message == "empty":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, content=b'{"type":"error","message":"private answer"}\n')

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert sender.send_messages(client, ["http", "connect", "stream", "empty"]) == (4, 4)
    assert capsys.readouterr().out == ""


def test_limit_and_data_order(tmp_path, monkeypatch):
    data = tmp_path / "data" / "eval"
    data.mkdir(parents=True)
    for name, messages in zip(sender.DATA_FILES, (["a", "b"], ["c"])):
        (data / name).write_text("\n".join(json.dumps({"message": m}) for m in messages), encoding="utf-8")
    monkeypatch.setattr(sender, "ROOT", tmp_path)
    assert sender.load_messages(1) == ["a"]
    assert sender.load_messages(99) == ["a", "b", "c"]
    with pytest.raises(SystemExit):
        sender.main(["--limit", "0"])


def test_redirect_does_not_send_to_remote():
    seen = []

    def handle(request):
        seen.append(str(request.url))
        return httpx.Response(307, headers={"location": "https://example.com/api/chat"})

    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=False) as client:
        assert sender.send_messages(client, ["one"]) == (1, 1)
    assert seen == [sender.CHAT_URL]


def test_truncated_response_without_done_is_failure():
    def handle(request):
        return httpx.Response(200, content=b'{"type":"delta","text":"partial answer"}\n')

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert sender.send_messages(client, ["one"]) == (1, 1)
