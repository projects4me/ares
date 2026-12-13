"""
Mnemosyne gateway for Clio (Clio D-005; contract: mnemosyne/docs/contract.md):

- facts(subject, acted_for, agent_id, repository=None): GET /facts
- conflicts(subject, acted_for, agent_id, repository=None): GET /conflicts
- validate(draft, acted_for, agent_id, subject=None, repository=None): POST /validate
- learn(payload, agent_id): POST /learn (the outcome of a suggestion, Clio D-006; 202 stored or duplicate)

The bearer is the agent's delegated token (a token source, adapters.gaia_docassist
GaiaDocassistClient.agent_token). `actedFor` (the person the agent acts for) goes on every call.

Configured from env: MNEMOSYNE_URL (unset: every call is Unavailable, logged once) and
MNEMOSYNE_TIMEOUT_SECONDS (default 3).

Nothing here raises into the pipeline: timeouts, network errors, 401, 403, 413, 5xx and an answer
that is not the contract all come back as Unavailable(reason). Tokens, drafts, facts and doc
content are never logged or put in a reason: status codes and counts only.
"""

import asyncio
import logging
import os
from typing import Awaitable, Callable, List, Optional

import httpx

from app.schemas.knowledge import (
    ClaimSource, Conflict, ConflictSide, ConflictsAnswer, ConflictsResult,
    Convention, Evidence, Exception_, Fact, FactsAnswer, FactsResult, IndexEntry, Position, Unavailable,
    LearnAnswer, LearnStored, ValidateAnswer, ValidateResult, Violation,
)
from app.telemetry import trace_context

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 3.0
TokenSource = Callable[[str], Awaitable[str]]


class MnemosyneClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str, token_source: TokenSource,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS):
        self._http = http
        self._timeout = timeout
        self._base_url = (base_url or "").rstrip("/")
        self._token_source = token_source
        self._warned = False

    @classmethod
    def from_env(cls, token_source: TokenSource) -> "MnemosyneClient":
        """A client on its own connection pool. Close it with aclose()."""
        timeout = _timeout_from_env()
        logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO line carries the query (subject, actedFor)
        return cls(httpx.AsyncClient(timeout=timeout), os.getenv("MNEMOSYNE_URL", ""), token_source, timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def facts(self, subject: str, acted_for: str, agent_id: str,
                    repository: Optional[str] = None) -> FactsAnswer:
        if not _present(acted_for):
            return self._unavailable("missing_acted_for")
        if not (subject or "").strip():
            return self._unavailable("missing_subject")
        params = {"subject": subject, "actedFor": acted_for}
        if repository:
            params["repository"] = repository
        body = await self._call("GET", "/facts", agent_id, params=params)
        if isinstance(body, Unavailable):
            return body
        try:
            return _facts(body)
        except (KeyError, TypeError, ValueError, AttributeError):
            return self._unavailable("bad_answer")

    async def validate(self, draft: str, acted_for: str, agent_id: str, subject: Optional[str] = None,
                       repository: Optional[str] = None) -> ValidateAnswer:
        if not _present(acted_for):
            return self._unavailable("missing_acted_for")
        payload = {"draft": draft, "actedFor": acted_for}
        if subject:
            payload["subject"] = subject
        if repository:
            payload["repository"] = repository
        body = await self._call("POST", "/validate", agent_id, json=payload)
        if isinstance(body, Unavailable):
            return body
        try:
            return _validate(body)
        except (KeyError, TypeError, ValueError, AttributeError):
            return self._unavailable("bad_answer")

    async def conflicts(self, subject: str, acted_for: str, agent_id: str,
                        repository: Optional[str] = None) -> ConflictsAnswer:
        if not _present(acted_for):
            return self._unavailable("missing_acted_for")
        if not (subject or "").strip():
            return self._unavailable("missing_subject")
        params = {"subject": subject, "actedFor": acted_for}
        if repository:
            params["repository"] = repository
        body = await self._call("GET", "/conflicts", agent_id, params=params)
        if isinstance(body, Unavailable):
            return body
        try:
            return _conflicts(body)
        except (KeyError, TypeError, ValueError, AttributeError):
            return self._unavailable("bad_answer")

    async def learn(self, payload: dict, agent_id: str) -> LearnAnswer:
        """Sends one suggestion outcome. 409, other 4xx, 503 and the rest come back as Unavailable(http_<status>);
        the payload (suggested and kept text) is never logged."""
        body = await self._call("POST", "/learn", agent_id, ok_status=202, json=payload)
        if isinstance(body, Unavailable):
            return body
        duplicate = body.get("duplicate") is True if isinstance(body, dict) else False
        return LearnStored(duplicate=duplicate)

    async def _call(self, method: str, path: str, agent_id: str, ok_status: int = 200, **kwargs):
        if not self._base_url:
            if not self._warned:
                self._warned = True
                logger.warning("MNEMOSYNE_URL is not set: workspace knowledge is unavailable")
            return Unavailable("not_configured")
        try:
            token = await asyncio.wait_for(self._token_source(agent_id), self._timeout)
        except asyncio.TimeoutError:
            return self._unavailable("token_timeout")
        except Exception:  # the token source failing (Gaia down, no grant) must not reach the pipeline
            return self._unavailable("token_error")
        try:
            # the httpx timeout is per phase; wait_for makes it a total deadline
            response = await asyncio.wait_for(self._http.request(method, self._base_url + path, headers={
                "Authorization": f"Bearer {token}", "Accept": "application/json",
                **trace_context.outbound_headers()}, **kwargs), self._timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            return self._unavailable("timeout")
        except httpx.InvalidURL:
            return self._unavailable("bad_url")
        except Exception:
            return self._unavailable("network")
        status = response.status_code
        if status != ok_status:
            return self._unavailable(f"http_{status}")
        try:
            body = response.json()
        except ValueError:
            return self._unavailable("bad_answer")
        if not isinstance(body, dict):
            return self._unavailable("bad_answer")
        return body

    def _unavailable(self, reason: str) -> Unavailable:
        logger.warning("Mnemosyne unavailable: %s", reason)
        return Unavailable(reason)


def _present(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _timeout_from_env() -> float:
    try:
        value = float(os.getenv("MNEMOSYNE_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def _evidence(items) -> List[Evidence]:
    return [Evidence(e["repository"], e["commit"], e["path"], int(e["lineStart"]), int(e["lineEnd"]))
            for e in items or []]


def _bool(value) -> bool:
    if not isinstance(value, bool):
        raise ValueError("bool")
    return value


def _list(value) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("list")
    return value


def _index(items) -> List[IndexEntry]:
    return [IndexEntry(i["repository"], i["indexedAt"], i["indexedCommit"], _bool(i["stale"]),
                       _list(i.get("reasons"))) for i in _list(items)]


def _facts(body: dict) -> FactsResult:
    status = body["status"]
    if status not in ("ok", "not_found"):
        raise ValueError(status)
    facts = [Fact(f["subject"], f["predicate"], f["value"], f["kind"], _evidence(f.get("evidence")))
             for f in body.get("facts") or []]
    conventions = [Convention(
        c["subject"], c["repository"], c["predicate"], c["value"], c["kind"], int(c["support"]), int(c["total"]),
        [Exception_(x["subject"], x["value"], _evidence(x.get("evidence"))) for x in c.get("exceptions") or []],
        _evidence(c.get("evidence"))) for c in body.get("conventions") or []]
    return FactsResult(body["subject"], status, facts, conventions, _index(body.get("index")), _bool(body["stale"]))


def _validate(body: dict) -> ValidateResult:
    status = body["status"]
    if status not in ("ok", "not_found"):
        raise ValueError(status)
    valid = body["valid"]
    if valid is not None and not isinstance(valid, bool):
        raise ValueError("valid")
    violations = []
    for v in body.get("violations") or []:
        p = v["position"]
        violations.append(Violation(
            v["identifier"], Position(int(p["offset"]), int(p["line"]), int(p["column"])), v["rule"], v["role"],
            v["expected"], v["message"], v["convention"], int(v["support"]), int(v["total"]),
            _evidence(v.get("evidence"))))
    return ValidateResult(body.get("subject"), status, valid, violations, _index(body.get("index")),
                          _bool(body["stale"]))


def _int_or_none(value) -> Optional[int]:
    return None if value is None else int(value)


def _side(s: dict) -> ConflictSide:
    source = s.get("source")
    claim = None if not source else ClaimSource(
        str(source["type"]), str(source["id"]), str(source.get("projectId") or ""), str(source.get("field") or ""),
        _int_or_none(source.get("offsetStart")), _int_or_none(source.get("offsetEnd")))
    value = s.get("value") or {}
    if not isinstance(value, dict):
        raise ValueError("value")
    return ConflictSide(s["role"], s["predicate"], value, claim, str(s.get("quote") or ""),
                        _evidence(s.get("evidence")))


def _conflicts(body: dict) -> ConflictsResult:
    status = body["status"]
    if status not in ("ok", "not_found"):
        raise ValueError(status)
    conflicts = [Conflict(c["kind"], c["subject"], c["predicate"], [_side(s) for s in _list(c["sides"])],
                          _bool(c.get("possiblyStale", False))) for c in _list(body.get("conflicts"))]
    return ConflictsResult(body["subject"], conflicts, _bool(body.get("truncated", False)))
