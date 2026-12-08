"""
An in-test fake of Mnemosyne (contract v1, mnemosyne/docs/contract.md) on loopback, port 0, for the
Clio issues that use workspace knowledge. Answers GET /facts and POST /validate with the contract's
examples, applies the acted-for filter (a repository only its viewers see is never answered to anyone
else: `not_found`, like a repository with no such subject), and can fail on demand.

    async with FakeMnemosyne() as server:
        server.fail_with = 503            # every call answers this status
        server.fail_with = "garbage"      # a 200 that is not JSON
        server.delay = 1.0                # seconds before answering (timeouts)
        server.requests                   # [(method, path, params_or_body, headers)]
"""

import asyncio
import contextlib
from typing import Dict, List, Optional, Set, Union

from aiohttp import web

REPO = "8f1c-gaia"
SECRET_REPO = "9a2d-secret"
COMMIT = "9d2d788"


def evidence(repository: str = REPO, path: str = "app/metadata/model/Workspace.php", start: int = 52, end: int = 58):
    return {"repository": repository, "commit": COMMIT, "path": path, "lineStart": start, "lineEnd": end}


def index_entry(repository: str = REPO, stale: bool = False):
    return {"repository": repository, "indexedAt": "2026-12-05T02:00:12Z", "indexedCommit": COMMIT, "stale": stale,
            "reasons": ["source_changed", "index_old"] if stale else []}


SOFT_DELETE = {
    "subject": "convention:field_role.soft_delete", "repository": REPO, "predicate": "uses",
    "value": {"role": "soft_delete", "field": "deleted", "type": "boolean"}, "kind": "convention",
    "support": 61, "total": 63,
    "exceptions": [{"subject": "model:Activity", "value": {"field": None},
                    "evidence": [evidence(path="app/metadata/model/Activity.php", start=1, end=40)]}],
    "evidence": [evidence()],
}

WORKSPACE_FACTS = [
    {"subject": "model:Workspace", "predicate": "has_field",
     "value": {"field": "deleted", "type": "boolean", "role": "soft_delete"}, "kind": "model",
     "evidence": [evidence()]},
    {"subject": "model:Workspace", "predicate": "table", "value": {"table": "workspaces"}, "kind": "model",
     "evidence": [evidence(start=5, end=5)]},
]

VIOLATION = {
    "identifier": "isDeleted", "position": {"offset": 30, "line": 3, "column": 4}, "rule": "field_role_name",
    "role": "soft_delete", "expected": "deleted", "message": "Soft-delete field is named 'deleted' in 61 of 63 models.",
    "convention": "convention:field_role.soft_delete", "support": 61, "total": 63, "evidence": [evidence()],
}


class FakeMnemosyne:
    def __init__(self, viewers: Optional[Dict[str, Set[str]]] = None, stale: bool = False):
        # repository -> the people who see it; SECRET_REPO is Ana's only.
        self.viewers = viewers if viewers is not None else {REPO: {"user-7", "user-8"}, SECRET_REPO: {"user-8"}}
        self.stale = stale
        self.conflicts: List[dict] = []  # answered for model:Workspace
        self.fail_with: Union[None, int, str] = None
        self.delay = 0.0
        self.requests: List[tuple] = []
        self.url = ""
        self._runner: Optional[web.AppRunner] = None

    def _visible(self, acted_for: str, repository: Optional[str]) -> List[str]:
        repos = [r for r, people in self.viewers.items() if acted_for in people]
        return [r for r in repos if repository is None or r == repository]

    async def _failure(self) -> Optional[web.Response]:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_with == "garbage":
            return web.Response(text="<html>not json</html>", content_type="text/html")
        if isinstance(self.fail_with, int):
            code = {401: "invalid_token", 403: "forbidden", 413: "draft_too_large", 503: "gaia_unavailable"}.get(
                self.fail_with, "error")
            return web.json_response({"error": {"code": code, "message": "refused"}}, status=self.fail_with)
        return None

    async def _facts(self, request: web.Request) -> web.Response:
        self.requests.append(("GET", request.path, dict(request.query), dict(request.headers)))
        failure = await self._failure()
        if failure:
            return failure
        subject = request.query.get("subject", "")
        if not subject:
            return web.json_response({"error": {"code": "invalid_request", "message": "no subject"}}, status=400)
        subject = subject if ":" in subject else f"model:{subject}"
        repos = self._visible(request.query.get("actedFor", ""), request.query.get("repository"))
        index = [index_entry(r, self.stale) for r in repos]
        found = subject == "model:Workspace" and REPO in repos
        facts = WORKSPACE_FACTS if found else []
        # A secret subject exists only in SECRET_REPO.
        if subject == "model:Vault" and SECRET_REPO in repos:
            found = True
            facts = [{"subject": subject, "predicate": "table", "value": {"table": "vaults"}, "kind": "model",
                      "evidence": [evidence(SECRET_REPO, "app/Vault.php", 1, 1)]}]
        conventions = [SOFT_DELETE] if (not found and REPO in repos) else []
        return web.json_response({"subject": subject, "status": "ok" if found else "not_found", "facts": facts,
                                  "conventions": conventions, "index": index,
                                  "stale": any(e["stale"] for e in index)})

    async def _validate(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(("POST", request.path, body, dict(request.headers)))
        failure = await self._failure()
        if failure:
            return failure
        if "draft" not in body:
            return web.json_response({"error": {"code": "invalid_request", "message": "no draft"}}, status=400)
        repos = self._visible(body.get("actedFor", ""), body.get("repository"))
        index = [index_entry(r, self.stale) for r in repos]
        stale = any(e["stale"] for e in index)
        subject = body.get("subject")
        if not index:
            return web.json_response({"subject": subject, "status": "not_found", "valid": None, "violations": [],
                                      "index": [], "stale": False})
        violations = [VIOLATION] if "isDeleted" in body["draft"] else []
        return web.json_response({"subject": subject, "status": "ok", "valid": not violations,
                                  "violations": violations, "index": index, "stale": stale})

    async def _conflicts(self, request: web.Request) -> web.Response:
        self.requests.append(("GET", request.path, dict(request.query), dict(request.headers)))
        failure = await self._failure()
        if failure:
            return failure
        subject = request.query.get("subject", "")
        conflicts = self.conflicts if subject in ("Workspace", "model:Workspace") else []
        return web.json_response({"subject": subject, "status": "ok", "conflicts": conflicts, "truncated": False,
                                  "index": [], "stale": False})

    async def __aenter__(self) -> "FakeMnemosyne":
        app = web.Application()
        app.router.add_get("/facts", self._facts)
        app.router.add_post("/validate", self._validate)
        app.router.add_get("/conflicts", self._conflicts)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{self._runner.addresses[0][1]}"
        return self

    async def __aexit__(self, *exc) -> None:
        with contextlib.suppress(Exception):
            await self._runner.cleanup()
