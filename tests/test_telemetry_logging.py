"""The JSON log formatter: the fields of a line, the correlation id of the current trace, and redaction."""

import json
import logging
import sys

from app.telemetry import json_logging, trace_context
from app.telemetry.json_logging import REDACTED, JsonFormatter

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def record(msg, *args, level=logging.INFO, extra=None, exc_info=None):
    logger = logging.getLogger("app.services.example")
    made = logger.makeRecord(logger.name, level, __file__, 10, msg, args, exc_info, extra=extra)
    return json.loads(JsonFormatter().format(made))


def test_a_line_has_the_agreed_fields():
    line = record("Indexed %s records", 3, level=logging.WARNING)
    assert line["msg"] == "Indexed 3 records"
    assert line["level"] == "warning"
    assert line["service"] == "ares"
    assert line["logger"] == "app.services.example"
    assert line["ts"].endswith("+00:00")
    assert "correlation_id" not in line  # no trace outside a request


def test_the_correlation_id_is_the_current_trace_id():
    token = trace_context.activate(trace_context.TraceContext.from_traceparent(TRACEPARENT))
    try:
        line = record("planned")
    finally:
        trace_context.deactivate(token)
    assert line["correlation_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"


def test_extra_fields_are_kept_and_deny_listed_ones_redacted():
    line = record("signed in", extra={"color_message": "\x1b[36msigned in\x1b[0m", "agent_id": "agent-1",
                                      "access_token": "abc", "client_secret": "s3",
                                      "body": {"apiKey": "k", "Password": "p", "items": [{"token": "t", "n": 1}]}})
    assert line["agent_id"] == "agent-1"
    assert "color_message" not in line
    assert line["access_token"] == REDACTED
    assert line["client_secret"] == REDACTED
    assert line["body"] == {"apiKey": REDACTED, "Password": REDACTED, "items": [{"token": REDACTED, "n": 1}]}


def test_deny_listed_pairs_and_bearer_credentials_in_the_message_are_redacted():
    line = record("retry with token=abc.def, password: 'hunter 2' and Authorization: Bearer eyJhbGciOi.x-y")
    assert "abc.def" not in line["msg"] and "hunter 2" not in line["msg"] and "eyJhbGciOi" not in line["msg"]
    assert "token=" + REDACTED in line["msg"]
    assert "password: " + REDACTED in line["msg"]


def test_quoted_names_in_a_logged_dict_and_secrets_in_string_extras_are_redacted():
    line = record("payload %s", {"api_key": "abc123", "password": "hunter2"},
                  extra={"url": "https://x/?token=t0k3n", "header": "Bearer eyJhbGciOi"})
    assert "abc123" not in line["msg"] and "hunter2" not in line["msg"]
    assert "t0k3n" not in line["url"] and "eyJhbGciOi" not in line["header"]


def test_an_extra_that_cannot_be_serialised_does_not_lose_the_line():
    circular = {}
    circular["self"] = circular
    line = record("still logged", extra={"loop": circular, "mapping": {(1, 2): "tuple key"}})
    assert line["msg"] == "still logged"


def test_a_logged_exception_is_in_the_line_redacted():
    try:
        raise ValueError("bad secret=xyz")
    except ValueError:
        line = record("failed", exc_info=sys.exc_info())
    assert "ValueError" in line["exc"]
    assert "xyz" not in line["exc"]


def test_install_routes_uvicorn_through_the_json_root_handler():
    root = logging.getLogger()
    saved = (root.handlers[:], root.level)
    uvicorn_access = logging.getLogger("uvicorn.access")
    saved_access = (uvicorn_access.handlers[:], uvicorn_access.propagate)
    try:
        uvicorn_access.handlers = [logging.NullHandler()]
        uvicorn_access.propagate = False
        json_logging.install("warning")
        assert len(root.handlers) == 1 and isinstance(root.handlers[0].formatter, JsonFormatter)
        assert root.level == logging.WARNING
        assert uvicorn_access.handlers == [] and uvicorn_access.propagate is True
    finally:
        root.handlers, _ = saved
        root.setLevel(saved[1])
        uvicorn_access.handlers, uvicorn_access.propagate = saved_access
