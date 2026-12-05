from app.adapters.anthropic_adapter import DEFAULT_MODEL, AnthropicAdapter


def _adapter(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return AnthropicAdapter()


def test_the_documented_default_model_is_used_when_no_env_is_set(monkeypatch):
    monkeypatch.delenv("ARES_DEFAULT_MODEL", raising=False)
    assert DEFAULT_MODEL == "claude-sonnet-5-5"
    assert _adapter(monkeypatch)._request([], {})["model"] == DEFAULT_MODEL


def test_the_env_model_wins_over_the_default_and_a_call_model_wins_over_both(monkeypatch):
    monkeypatch.setenv("ARES_DEFAULT_MODEL", "from-env")
    adapter = _adapter(monkeypatch)
    assert adapter._request([], {})["model"] == "from-env"
    assert adapter._request([], {"model": "from-call"})["model"] == "from-call"
