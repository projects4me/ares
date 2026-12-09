"""POST /clio/requests: 202 once queued, 422 for an invalid body, 503 when Clio is off or full."""

import pytest
from fastapi.testclient import TestClient

from pydantic import ValidationError

from app.dependencies import get_clio_runner
from app.factories.clio_factory import ClioFactory
from app.main import app
from app.schemas.clio import ClioRequest
from app.services.clio_runner import Submitted

BODY = {"requestId": "req-1", "docId": "doc-1", "projectId": "proj-1", "kind": "ask",
        "prompt": "Summarise the risks section", "agentId": "agent-clio", "actedFor": "user-1"}


class FakeRunner:
    def __init__(self, answer=Submitted.QUEUED):
        self.answer = answer
        self.submitted = []

    def submit(self, request):
        self.submitted.append(request)
        return self.answer


@pytest.fixture
def runner():
    return FakeRunner()


@pytest.fixture
def clio(runner):
    app.dependency_overrides[get_clio_runner] = lambda: runner
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_queues_the_request_and_answers_202_without_content(clio, runner):
    response = clio.post("/clio/requests", json=BODY)
    assert response.status_code == 202
    assert response.content == b""
    assert [r.requestId for r in runner.submitted] == ["req-1"]
    assert runner.submitted[0].kind == "ask" and runner.submitted[0].agentId == "agent-clio"


def test_a_request_already_queued_is_accepted_again(clio, runner):
    runner.answer = Submitted.ALREADY_QUEUED
    assert clio.post("/clio/requests", json=BODY).status_code == 202


@pytest.mark.parametrize("change", [
    {"kind": "complete"},
    {"kind": "proactive"},
    {"prompt": "   "},
    {"prompt": "x" * 20001},
    {"requestId": ""},
    {"agentId": None},
    {"unexpected": "field"},
])
def test_an_invalid_body_is_422_and_not_queued(clio, runner, change):
    response = clio.post("/clio/requests", json={**BODY, **change})
    assert response.status_code == 422
    assert runner.submitted == []


@pytest.mark.parametrize("missing", ["requestId", "docId", "projectId", "kind", "agentId", "actedFor"])
def test_a_missing_field_is_422(clio, runner, missing):
    body = {k: v for k, v in BODY.items() if k != missing}
    assert clio.post("/clio/requests", json=body).status_code == 422
    assert runner.submitted == []


def test_ask_without_a_prompt_is_422(clio, runner):
    body = {k: v for k, v in BODY.items() if k != "prompt"}
    assert clio.post("/clio/requests", json=body).status_code == 422
    assert clio.post("/clio/requests", json={**body, "prompt": None}).status_code == 422
    assert runner.submitted == []


def test_review_without_a_prompt_is_accepted(clio, runner):
    body = {k: v for k, v in BODY.items() if k != "prompt"}
    assert clio.post("/clio/requests", json={**body, "kind": "review"}).status_code == 202
    assert runner.submitted[0].prompt is None


def test_review_with_a_null_prompt_is_accepted(clio, runner):
    assert clio.post("/clio/requests", json={**BODY, "kind": "review", "prompt": None}).status_code == 202
    assert runner.submitted[0].prompt is None


def test_review_with_a_blank_prompt_is_422(clio, runner):
    assert clio.post("/clio/requests", json={**BODY, "kind": "review", "prompt": "  "}).status_code == 422
    assert runner.submitted == []


def test_review_is_a_kind(clio, runner):
    assert clio.post("/clio/requests", json={**BODY, "kind": "review"}).status_code == 202


def test_clio_off_is_503():
    app.dependency_overrides[get_clio_runner] = lambda: None
    try:
        response = TestClient(app).post("/clio/requests", json=BODY)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"detail": "Clio is off"}


@pytest.mark.parametrize("answer, detail", [
    (Submitted.NOT_RUNNING, "Clio is off"),
    (Submitted.FULL, "Clio is busy; too many requests are waiting"),
])
def test_a_stopped_or_full_runner_is_503(clio, runner, answer, detail):
    runner.answer = answer
    response = clio.post("/clio/requests", json=BODY)
    assert response.status_code == 503
    assert response.json() == {"detail": detail}


def test_without_a_pipeline_clio_is_off(monkeypatch):
    for name in ("GAIA_URL", "GAIA_CLIENT_ID", "GAIA_CLIENT_SECRET"):
        monkeypatch.setenv(name, "set")
    assert ClioFactory.create_clio_runner() is None


def test_without_gaia_settings_clio_is_off(monkeypatch):
    monkeypatch.delenv("GAIA_CLIENT_SECRET", raising=False)
    assert ClioFactory.create_clio_runner(object()) is None


def test_with_a_pipeline_and_gaia_settings_clio_has_a_runner(monkeypatch):
    for name in ("GAIA_URL", "GAIA_CLIENT_ID", "GAIA_CLIENT_SECRET"):
        monkeypatch.setenv(name, "set")
    runner = ClioFactory.create_clio_runner(object())
    assert runner is not None and not runner.running


def test_the_request_repr_never_holds_the_prompt(clio, runner):
    clio.post("/clio/requests", json=BODY)
    request = runner.submitted[0]
    assert "Summarise" not in repr(request) and "Summarise" not in str(request)


def test_model_config_and_provider_are_optional_and_reach_the_runner(clio, runner):
    config = {"model": "m", "models": {"writer": "w"}, "maxTokens": 100}
    assert clio.post("/clio/requests", json={**BODY, "modelConfig": config, "provider": " anthropic "}).status_code == 202
    assert runner.submitted[0].modelConfig == config and runner.submitted[0].provider == "anthropic"
    assert clio.post("/clio/requests", json={**BODY, "modelConfig": None, "provider": None}).status_code == 202
    clio.post("/clio/requests", json=BODY)
    assert runner.submitted[-1].modelConfig is None and runner.submitted[-1].provider is None


@pytest.mark.parametrize("change", [{"modelConfig": "junk"}, {"modelConfig": ["m"]}, {"provider": "x" * 51},
                                    {"modelConfig": {"model": "x" * 5000}}])
def test_a_model_config_not_an_object_or_a_long_provider_is_422(clio, runner, change):
    assert clio.post("/clio/requests", json={**BODY, **change}).status_code == 422
    assert runner.submitted == []


def test_block_ids_are_optional_and_reach_the_runner(clio, runner):
    ids = ["abc123def456", "zz9900aa11bb"]
    assert clio.post("/clio/requests", json={**BODY, "blockIds": ids}).status_code == 202
    assert runner.submitted[0].blockIds == ids


def test_block_ids_missing_is_none(clio, runner):
    clio.post("/clio/requests", json=BODY)
    assert runner.submitted[0].blockIds is None


def test_fifty_block_ids_are_accepted(clio, runner):
    assert clio.post("/clio/requests", json={**BODY, "blockIds": ["abc123def456"] * 50}).status_code == 202


@pytest.mark.parametrize("block_ids", [
    ["abc123def456"] * 51,
    ["short"],
    ["ABC123DEF456"],
    ["abc123def4567"],
    ["abc123def45-"],
    [None],
    "abc123def456",
])
def test_invalid_block_ids_are_422(clio, runner, block_ids):
    assert clio.post("/clio/requests", json={**BODY, "blockIds": block_ids}).status_code == 422
    assert runner.submitted == []


def test_block_ids_on_review_are_422(clio, runner):
    response = clio.post("/clio/requests", json={**BODY, "kind": "review", "blockIds": ["abc123def456"]})
    assert response.status_code == 422
    assert runner.submitted == []


@pytest.mark.parametrize("block_ids", [[], None])
def test_empty_or_null_block_ids_on_review_are_accepted(clio, runner, block_ids):
    response = clio.post("/clio/requests", json={**BODY, "kind": "review", "blockIds": block_ids})
    assert response.status_code == 202


def test_block_hashes_are_422_from_gaia(clio, runner):
    response = clio.post("/clio/requests", json={**BODY, "blockHashes": {"aaaaaaaaaaaa": "h"}})
    assert response.status_code == 422


def test_block_hashes_are_only_accepted_on_a_proactive_request():
    base = dict(requestId="r", docId="d", projectId="p", agentId="a", actedFor="u", blockIds=["aaaaaaaaaaaa"],
                blockHashes={"aaaaaaaaaaaa": "h"})
    assert ClioRequest(kind="proactive", **base).blockHashes == {"aaaaaaaaaaaa": "h"}
    with pytest.raises(ValidationError):
        ClioRequest(kind="ask", prompt="x", **base)


def test_the_request_repr_shows_only_the_block_count(clio, runner):
    clio.post("/clio/requests", json={**BODY, "blockIds": ["abc123def456"]})
    text = repr(runner.submitted[0])
    assert "blockIds=1" in text and "abc123def456" not in text
