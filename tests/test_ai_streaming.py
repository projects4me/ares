import asyncio

import pytest

from app.adapters.anthropic_adapter import AnthropicAdapter
from app.adapters.base_ai_adapter import StreamResult
from app.services.ai_call import AIProviderError, stream_model
from app.services.docs_settings import ModelSettings

SETTINGS = ModelSettings(model="m", max_tokens=50)


class FakeStream:
    def __init__(self, deltas, stop_reason="end_turn", fail=False):
        self.deltas, self.stop_reason, self.fail = deltas, stop_reason, fail
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True

    @property
    def text_stream(self):
        async def gen():
            for d in self.deltas:
                yield d
            if self.fail:
                raise RuntimeError("boom")
        return gen()

    async def get_final_message(self):
        usage = type("U", (), {"input_tokens": 11, "output_tokens": 7})()
        return type("M", (), {"usage": usage, "stop_reason": self.stop_reason})()


class FakeClient:
    def __init__(self, stream):
        self.s = stream
        self.requests = []
        self.messages = self

    def stream(self, **request):
        self.requests.append(request)
        return self.s


def adapter_with(stream, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    adapter = AnthropicAdapter()
    adapter.client = FakeClient(stream)
    return adapter


async def collect(it):
    return [x async for x in it]


def run(coro):
    return asyncio.run(coro)


def test_deltas_in_order_then_usage(monkeypatch):
    stream = FakeStream(["a", "b", "c"])
    adapter = adapter_with(stream, monkeypatch)
    items = run(collect(adapter.chat_stream([{"role": "user", "content": "x"}], system="s")))
    assert items == ["a", "b", "c", StreamResult(11, 7, "end_turn")]
    assert adapter.client.requests[0]["system"] == "s"


def test_truncated_reply_is_reported(monkeypatch):
    adapter = adapter_with(FakeStream(["a"], stop_reason="max_tokens"), monkeypatch)
    assert run(collect(adapter.chat_stream([])))[-1].stop_reason == "max_tokens"


def test_stream_model_raises_provider_error(monkeypatch):
    adapter = adapter_with(FakeStream(["a"], fail=True), monkeypatch)
    with pytest.raises(AIProviderError, match="boom"):
        run(collect(stream_model(adapter, SETTINGS, "sys", "user")))
    assert adapter.client.s.closed


def test_stream_model_rejects_cut_off_unless_allowed(monkeypatch):
    adapter = adapter_with(FakeStream(["a"], stop_reason="max_tokens"), monkeypatch)
    with pytest.raises(AIProviderError, match="token limit"):
        run(collect(stream_model(adapter, SETTINGS, "sys", "user")))
    items = run(collect(stream_model(adapter, SETTINGS, "sys", "user", allow_truncated=True)))
    assert items[-1].stop_reason == "max_tokens"


def test_cancel_closes_the_provider_stream(monkeypatch):
    stream = FakeStream(["a", "b", "c"])
    adapter = adapter_with(stream, monkeypatch)

    async def go():
        it = stream_model(adapter, SETTINGS, "sys", "user")
        assert await it.__anext__() == "a"
        await it.aclose()
        assert stream.closed  # checked before the loop's shutdown could close it
    run(go())


def test_fake_adapter_streams_and_closes(fake_adapter):
    fake_adapter.deltas = ["x", "y"]
    fake_adapter.input_tokens, fake_adapter.output_tokens = 3, 2
    items = run(collect(stream_model(fake_adapter, SETTINGS, "sys", "user")))
    assert items == ["x", "y", StreamResult(3, 2, "end_turn")]
    assert fake_adapter.stream_closed


def test_chat_keeps_tokens_used_and_adds_input_tokens(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    adapter = AnthropicAdapter()
    usage = type("U", (), {"input_tokens": 11, "output_tokens": 7})()
    reply = type("R", (), {"content": [type("B", (), {"type": "text", "text": "hi"})()],
                           "usage": usage, "stop_reason": "end_turn"})()

    async def create(**request):
        return reply
    adapter.client = type("C", (), {"messages": type("M", (), {"create": staticmethod(create)})()})()
    result = run(adapter.chat([{"role": "user", "content": "x"}]))
    assert result["response"] == "hi" and result["tokens_used"] == 7 and result["input_tokens"] == 11
