"""The Clio session pipeline with a fake session and fake adapter: endings, retry once, usage. No live calls."""

import asyncio

import pytest

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.schemas import collab_errors as errors
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import Closed, Stopped
from app.services.clio_ports import ClioPipelineError
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_usage import UsageMeter
from app.services.clio_settings import (GATE, VALIDATOR, WRITER, ClioSettings, ModelPrice, settings_for_agent,
                                        settings_from_env)

REQUEST = ClioRequest(requestId="req-1", docId="doc-1", projectId="p", kind="ask", prompt="secret prompt",
                      agentId="agent-1", actedFor="user-1")
SETTINGS = ClioSettings(model="m1", retry_wait_seconds=0.01, prices={"m1": ModelPrice(3.0, 15.0)})


class FakeSession:
    def __init__(self, stops=None):
        self.view = DocView()
        self.view.seq = 1
        self.closed = False
        self.events = asyncio.Queue()
        self.stopped_with = None
        self.aclosed = False
        self.updates = 0

    async def wait_for_update(self, after_seq=None, timeout=None):
        self.updates += 1
        return self.view.seq

    async def next_event(self, timeout=None):
        return await self.events.get()

    async def stop(self, reason):
        self.stopped_with = reason
        self.closed = True

    async def aclose(self):
        self.aclosed = True
        self.closed = True


class FakeConnector:
    def __init__(self, session=None, error=None):
        self.session = session or FakeSession()
        self.error = error
        self.opened = []

    async def open(self, doc_id, request_id, agent_id):
        self.opened.append((doc_id, request_id, agent_id))
        if self.error:
            raise self.error
        return self.session


class FakeAdapter(BaseAIAdapter):
    def __init__(self, fail=False, error=None):
        self.fail = fail
        self.error = error
        self.models = []

    async def chat(self, message, **kwargs):
        raise NotImplementedError

    async def chat_stream(self, messages, **kwargs):
        self.models.append(kwargs.get("model"))
        yield "hi"
        if self.fail:
            raise self.error or RuntimeError("provider said: secret prompt")
        yield StreamResult(100, 50, "end_turn")

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {}

    async def authenticate(self):
        return {}


class Handler:
    def __init__(self, fn):
        self.fn = fn

    async def handle(self, work):
        await self.fn(work)


def run(handler, connector=None, settings=SETTINGS, kind="ask", provider=None, request=REQUEST):
    connector = connector or FakeConnector()
    pipeline = CollabClioPipeline(connector, {kind: Handler(handler)} if handler else {}, settings, provider)
    return asyncio.run(pipeline.run(request)), connector


async def noop(work):
    pass


def test_done_opens_as_the_agent_and_stops_the_session():
    outcome, connector = run(noop)
    assert outcome.status == DocassistStatus.DONE and outcome.reason is None
    assert connector.opened == [("doc-1", "req-1", "agent-1")]
    assert connector.session.stopped_with == "done"


def test_a_kind_without_a_handler_fails_not_supported_without_a_session():
    outcome, connector = run(None)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "not_supported")
    assert connector.opened == []


@pytest.mark.parametrize("error,reason", [
    (errors.DocLocked(), "doc_locked"), (errors.NoWriter(), "no_writer"), (errors.Forbidden(), "access_lost"),
    (errors.RequestMismatch(), "access_lost"), (errors.BadMessage(), "protocol"),
    (errors.SessionClosed(None, "down"), "protocol"),
])
def test_open_refusals_map_to_a_reason(error, reason):
    outcome, _ = run(noop, FakeConnector(error=error))
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, reason)


@pytest.mark.parametrize("server,status,reason", [
    ("request_closed", DocassistStatus.STOPPED, "request_closed"),
    ("cancelled", DocassistStatus.STOPPED, "cancelled"),
    ("locked", DocassistStatus.FAILED, "doc_locked"),
    ("deleted", DocassistStatus.FAILED, "access_lost"),
    ("access_lost", DocassistStatus.FAILED, "access_lost"),
    ("schema_version", DocassistStatus.FAILED, "protocol"),
    ("disconnected", DocassistStatus.FAILED, "protocol"),
    ("failed", DocassistStatus.FAILED, "protocol"),
])
def test_server_stopped_reasons(server, status, reason):
    connector = FakeConnector()

    async def wait_forever(work):
        connector.session.events.put_nowait(Stopped(server))
        await asyncio.Event().wait()

    outcome, _ = run(wait_forever, connector)
    assert (outcome.status, outcome.reason) == (status, reason)
    assert connector.session.stopped_with is None and connector.session.aclosed


def test_a_close_without_stopped_ends_as_the_error_it_carried():
    connector = FakeConnector()

    async def wait_forever(work):
        connector.session.events.put_nowait(Closed(4403, "x", errors.DocLocked()))
        await asyncio.Event().wait()

    outcome, _ = run(wait_forever, connector)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_locked")


def test_the_handler_cancelled_by_the_runner_stops_with_usage():
    connector = FakeConnector()

    async def go():
        async def work_then_wait(work):
            async for _ in work.meter.stream(FakeAdapter(), []):
                pass
            await asyncio.Event().wait()

        pipeline = CollabClioPipeline(connector, {"ask": Handler(work_then_wait)}, SETTINGS)
        task = asyncio.create_task(pipeline.run(REQUEST))
        await asyncio.sleep(0.05)
        task.cancel()
        return await task

    outcome = asyncio.run(go())
    assert outcome.status == DocassistStatus.STOPPED and outcome.reason == "cancelled"
    assert outcome.usage.input_tokens == 100 and connector.session.stopped_with == "cancelled"


def test_usage_sums_every_call_and_costs_at_the_model_price():
    async def two_calls(work):
        for _ in range(2):
            async for _ in work.meter.stream(FakeAdapter(), []):
                pass

    outcome, _ = run(two_calls)
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (200, 100)
    assert outcome.usage.cost_usd == pytest.approx((200 * 3 + 100 * 15) / 1_000_000)


def test_cost_is_zero_without_a_price():
    async def call(work):
        async for _ in work.meter.stream(FakeAdapter(), []):
            pass

    outcome, _ = run(call, settings=ClioSettings(model="m1"))
    assert outcome.usage.input_tokens == 100 and outcome.usage.cost_usd == 0.0


def test_a_model_failure_is_model_error_with_usage_and_no_message():
    async def failing(work):
        async for _ in work.meter.stream(FakeAdapter(), []):
            pass
        async for _ in work.meter.stream(FakeAdapter(fail=True), []):
            pass

    outcome, connector = run(failing)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "model_error")
    assert outcome.usage.input_tokens == 100
    assert connector.session.stopped_with == "failed"


def test_a_provider_404_is_model_not_found_and_logs_the_model_not_the_prompt(caplog):
    class NotFound(Exception):
        status_code = 404

    async def failing(work):
        async for _ in work.meter.stream(FakeAdapter(fail=True, error=NotFound("secret prompt")), [], model="gone-1"):
            pass

    with caplog.at_level("ERROR"):
        outcome, _ = run(failing)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "model_not_found")
    assert "gone-1" in caplog.text and "secret prompt" not in caplog.text


def test_a_pipeline_error_reason_is_kept():
    async def failing(work):
        raise ClioPipelineError("custom_reason")

    outcome, _ = run(failing)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "custom_reason")


def make_sender(session, errs):
    sent = []

    async def send(view):
        sent.append(view)
        if errs:
            raise errs.pop(0)
        return "sent"

    return send, sent


@pytest.mark.parametrize("first", [errors.Stale(), errors.Conflict(), errors.LeaseConflict()])
def test_a_refused_write_is_sent_once_more_after_a_feed_update(first):
    connector = FakeConnector()
    results = []

    async def writer(work):
        send, sent = make_sender(work.session, [first])
        results.append(await work.write(send))
        results.append(len(sent))

    outcome, _ = run(writer, connector)
    assert outcome.status == DocassistStatus.DONE and results == ["sent", 2]
    assert connector.session.updates == 1


def test_a_second_refusal_gives_up_doc_busy_never_a_third_try():
    connector = FakeConnector()
    sent_counts = []

    async def writer(work):
        send, sent = make_sender(work.session, [errors.Stale(), errors.Stale(), errors.Stale()])
        try:
            await work.write(send)
        finally:
            sent_counts.append(len(sent))

    outcome, _ = run(writer, connector)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")
    assert sent_counts == [2]


def test_other_write_errors_are_not_retried():
    async def writer(work):
        send, sent = make_sender(work.session, [errors.InvalidContent()])
        await work.write(send)

    outcome, _ = run(writer)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "protocol")


def test_the_retry_goes_out_even_when_the_feed_stays_quiet():
    connector = FakeConnector()

    async def quiet(after_seq=None, timeout=None):
        raise asyncio.TimeoutError

    connector.session.wait_for_update = quiet
    results = []

    async def writer(work):
        send, _ = make_sender(work.session, [errors.Stale()])
        results.append(await work.write(send))

    outcome, _ = run(writer, connector)
    assert outcome.status == DocassistStatus.DONE and results == ["sent"]


def test_settings_come_from_the_agents_model_config_with_env_fallback():
    base = ClioSettings(model="env-model", max_tokens=1000)
    got = settings_for_agent({"model": "agent-model", "maxTokens": 50}, base)
    assert (got.model, got.max_tokens) == ("agent-model", 50)
    for bad in ({"model": 5, "maxTokens": "x"}, {"maxTokens": -1}, {"maxTokens": True}, "junk", None):
        got = settings_for_agent(bad, base)
        assert (got.model, got.max_tokens) == ("env-model", 1000)


def test_models_per_role_fall_back_to_model_then_env():
    base = ClioSettings(model="env-model")
    got = settings_for_agent({"model": "agent-model", "models": {"writer": " w1 ", "validator": "", "gate": "g"}},
                             base)
    assert (got.model_for(WRITER), got.model_for(VALIDATOR)) == ("w1", "agent-model")
    assert got.model_for(GATE) == "g"
    got = settings_for_agent({"models": {"validator": "v1"}}, base)
    assert (got.model_for(WRITER), got.model_for(VALIDATOR)) == ("env-model", "v1")
    for bad in ({"models": "w1"}, {"models": {"writer": 5}}, {"models": None}):
        assert settings_for_agent(bad, base).model_for(WRITER) == "env-model"
    for bad in ({"model": "x" * 201}, {"models": {"writer": "x" * 201}}):
        assert settings_for_agent(bad, base).model_for(WRITER) == "env-model"


def test_an_unpriced_model_costs_0_with_a_warning(caplog):
    meter = UsageMeter(ClioSettings(model="m1", prices={"m1": ModelPrice(3.0, 15.0)}))
    meter.add("other", 1000, 1000)
    meter.add("m1", 1000, 1000)
    with caplog.at_level("WARNING"):
        assert meter.usage().cost_usd == 0.018
    assert "'other' has no price" in caplog.text and "'m1'" not in caplog.text


def test_the_run_uses_the_model_config_in_the_request():
    seen = []

    async def call(work):
        seen.append((work.settings.model, work.settings.max_tokens))

    request = REQUEST.model_copy(update={"modelConfig": {"model": "agent-model", "maxTokens": 77}})
    run(call, request=request)
    assert seen == [("agent-model", 77)]


def test_without_a_model_config_the_run_uses_env_settings():
    seen = []

    async def call(work):
        seen.append(work.settings.model)

    outcome, _ = run(call)
    assert outcome.status == DocassistStatus.DONE and seen == ["m1"]


def test_the_meter_calls_the_roles_model_and_prices_it():
    adapter = FakeAdapter()
    settings = ClioSettings(model="m1", models={"validator": "v1"},
                            prices={"m1": ModelPrice(3.0, 15.0), "v1": ModelPrice(1.0, 5.0)})

    async def call(work):
        async for _ in work.meter.stream(adapter, []):
            pass
        async for _ in work.meter.stream(adapter, [], role=VALIDATOR):
            pass

    outcome, _ = run(call, settings=settings)
    assert adapter.models == ["m1", "v1"]
    assert outcome.usage.cost_usd == pytest.approx((100 * 3 + 50 * 15 + 100 * 1 + 50 * 5) / 1_000_000)


@pytest.mark.parametrize("provider", [None, "", "anthropic", "Anthropic"])
def test_a_request_on_the_pipelines_provider_runs(provider):
    request = REQUEST.model_copy(update={"provider": provider})
    outcome, connector = run(noop, provider="anthropic", request=request)
    assert outcome.status == DocassistStatus.DONE and connector.opened


def test_a_request_on_another_provider_fails_before_any_session():
    request = REQUEST.model_copy(update={"provider": "openai"})
    outcome, connector = run(noop, provider="anthropic", request=request)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "provider_not_supported")
    assert connector.opened == []


def test_clio_model_is_unset_by_default_so_the_adapter_default_applies(monkeypatch):
    monkeypatch.delenv("CLIO_MODEL", raising=False)
    assert settings_from_env().model is None


def test_env_settings_and_prices(monkeypatch):
    monkeypatch.setenv("CLIO_MODEL", "m")
    monkeypatch.setenv("CLIO_MAX_TOKENS", "bad")
    monkeypatch.setenv("CLIO_MODEL_PRICES", '{"m": {"input": 2, "output": 10}}')
    s = settings_from_env()
    assert s.model == "m" and s.max_tokens == 4000
    assert s.cost_usd("m", 1_000_000, 1_000_000) == 12.0
    monkeypatch.setenv("CLIO_MODEL_PRICES", "nope")
    assert settings_from_env().cost_usd("m", 10, 10) == 0.0
