"""Model-call metrics: recorded once per call by the Anthropic adapter, with the pinned GenAI names,
and never with prompt or completion text."""

import asyncio
from types import SimpleNamespace

import pytest

from app.adapters.anthropic_adapter import AnthropicAdapter
from app.telemetry import genai


class FakeHistogram:
    def __init__(self):
        self.calls = []

    def record(self, value, attributes):
        self.calls.append((value, attributes))


class FakeMeter:
    def __init__(self):
        self.instruments = {}

    def create_histogram(self, name, unit="", description=""):
        return self.instruments.setdefault(name, FakeHistogram())


class FakeMessages:
    def __init__(self, fail=False):
        self.fail = fail

    async def create(self, **request):
        if self.fail:
            raise RuntimeError("boom secret prompt")
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="the completion")],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
            stop_reason="end_turn",
        )


class FakeStreamContext:
    def __init__(self, fail):
        self.fail = fail

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def text_stream(self):
        async def gen():
            yield "the completion"
            if self.fail:
                raise RuntimeError("cut")
        return gen()

    async def get_final_message(self):
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=5, output_tokens=3), stop_reason="end_turn")


class FakeStreamMessages(FakeMessages):
    def stream(self, **request):
        return FakeStreamContext(self.fail)


@pytest.fixture
def meter():
    fake = FakeMeter()
    genai.install(genai.GenAIMetrics(fake))
    yield fake
    genai.install(None)


def adapter(monkeypatch, messages):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    a = AnthropicAdapter()
    a.client = SimpleNamespace(messages=messages)
    return a


def test_the_conventions_version_is_pinned():
    assert genai.CONVENTIONS_VERSION == "1.37.0"


def test_a_chat_records_duration_and_token_usage(monkeypatch, meter):
    result = asyncio.run(adapter(monkeypatch, FakeMessages()).chat("secret prompt", model="m1"))
    assert result["success"]
    (seconds, attrs), = meter.instruments[genai.DURATION].calls
    assert seconds >= 0
    assert attrs == {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m1",
                     "gen_ai.provider.name": "anthropic", "outcome": "success"}
    tokens = {a["gen_ai.token.type"]: v for v, a in meter.instruments[genai.TOKEN_USAGE].calls}
    assert tokens == {"input": 11, "output": 7}


def test_a_failed_chat_records_an_error_outcome_without_tokens_or_text(monkeypatch, meter):
    result = asyncio.run(adapter(monkeypatch, FakeMessages(fail=True)).chat("secret prompt", model="m1"))
    assert not result["success"]
    (_, attrs), = meter.instruments[genai.DURATION].calls
    assert attrs["outcome"] == "error"
    assert genai.TOKEN_USAGE not in meter.instruments or not meter.instruments[genai.TOKEN_USAGE].calls
    assert "secret" not in repr([i.calls for i in meter.instruments.values()])


def test_a_stream_records_once_when_it_ends(monkeypatch, meter):
    async def run():
        return [x async for x in adapter(monkeypatch, FakeStreamMessages()).chat_stream([], model="m2")]
    asyncio.run(run())
    (_, attrs), = meter.instruments[genai.DURATION].calls
    assert attrs["gen_ai.request.model"] == "m2" and attrs["outcome"] == "success"
    assert len(meter.instruments[genai.TOKEN_USAGE].calls) == 2


def test_a_failed_stream_records_an_error(monkeypatch, meter):
    async def run():
        return [x async for x in adapter(monkeypatch, FakeStreamMessages(fail=True)).chat_stream([], model="m2")]
    with pytest.raises(RuntimeError):
        asyncio.run(run())
    (_, attrs), = meter.instruments[genai.DURATION].calls
    assert attrs["outcome"] == "error"


def test_nothing_is_recorded_or_raised_when_metrics_are_off(monkeypatch):
    genai.install(None)
    assert asyncio.run(adapter(monkeypatch, FakeMessages()).chat("x"))["success"]


def test_a_stream_closed_early_is_not_counted_as_an_error(monkeypatch, meter):
    async def run():
        stream = adapter(monkeypatch, FakeStreamMessages()).chat_stream([], model="m2")
        await stream.__anext__()
        await stream.aclose()
    asyncio.run(run())
    assert genai.DURATION not in meter.instruments or not meter.instruments[genai.DURATION].calls
