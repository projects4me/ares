import pytest
from fastapi.testclient import TestClient

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.dependencies import get_ai_adapter
from app.main import app


class FakeAdapter(BaseAIAdapter):
    """Records each chat call and answers with a canned reply; never calls a provider."""

    def __init__(self):
        self.reply = ""
        self.error = None
        self.stop_reason = "end_turn"
        self.calls = []
        self.deltas = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.stream_closed = None

    async def chat(self, message, **kwargs):
        self.calls.append({"message": message, **kwargs})
        if self.error:
            return {"success": False, "error": self.error, "provider": "fake"}
        return {"success": True, "response": self.reply, "provider": "fake", "stop_reason": self.stop_reason}

    async def chat_stream(self, messages, **kwargs):
        self.calls.append({"message": messages, **kwargs})
        self.stream_closed = False
        try:
            for delta in self.deltas:
                yield delta
            if self.error:
                raise Exception(self.error)
            yield StreamResult(input_tokens=self.input_tokens, output_tokens=self.output_tokens,
                               stop_reason=self.stop_reason)
        finally:
            self.stream_closed = True

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {"success": True, "provider": "fake"}

    async def authenticate(self):
        return {"success": True, "provider": "fake"}


@pytest.fixture
def fake_adapter():
    return FakeAdapter()


@pytest.fixture
def client(fake_adapter):
    app.dependency_overrides[get_ai_adapter] = lambda: fake_adapter
    yield TestClient(app)
    app.dependency_overrides.clear()
