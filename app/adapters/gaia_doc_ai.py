"""
Gaia gateway for a doc's AI settings (Gaia Docs D-013), read as the ares service client (rbac D-066):

- ai_mode(doc_id): GET /api/v1/doc/<id>, its `aiMode` (off, asked, mine, everywhere). Gaia lets the
  service read only docs in projects whose AI is on, so a doc it hides (403/404) is `off`, and so is
  a mode Clio does not know: Clio never acts on its own unless Gaia clearly says it may.
- opted_out(doc_id): the people with a Docaioptout row on the doc, from
  GET /api/v1/docaioptout?query=((Docaioptout.docId : <id>)), paged until a page comes back empty.

Other failures raise the errors in gaia_errors, so the caller does not run (scopes doc.get,
docaioptout.get on the ares client).
"""

import re
from typing import FrozenSet, List
from urllib.parse import quote

import httpx

from app.adapters import gaia_transport as transport
from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_errors import GaiaUnavailable
from app.schemas.clio_proactive import AI_MODE_ASKED, AI_MODE_EVERYWHERE, AI_MODE_MINE, AI_MODE_OFF

OPT_OUT_RESOURCE = "docaioptout"
KNOWN_MODES = (AI_MODE_OFF, AI_MODE_ASKED, AI_MODE_MINE, AI_MODE_EVERYWHERE)
PAGE_SIZE = 100
MAX_PAGES = 50
# A Gaia record id. Anything else is refused before it reaches Gaia's query language, where `)` or
# `:` would change the filter and could drop opt-outs.
_RECORD_ID = re.compile(r"[0-9A-Za-z-]{1,64}")


class GaiaDocAIClient:
    """Owns the service reads of a doc's AI mode and its opt-outs."""

    def __init__(self, http: httpx.AsyncClient, auth: GaiaAuth):
        self._http = http
        self._auth = auth

    @classmethod
    def from_env(cls) -> "GaiaDocAIClient":
        """A client on its own connection pool, signed in as the ares service client from env. Close it with aclose()."""
        http = httpx.AsyncClient(timeout=transport.timeout_from_env())
        return cls(http, GaiaAuth.from_env(http))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def ai_mode(self, doc_id: str) -> str:
        if not doc_id:
            raise ValueError("A doc id is required")
        response = await transport.send(self._http, self._auth, "GET", f"doc/{quote(doc_id, safe='')}")
        if response.status_code in (403, 404):
            return AI_MODE_OFF
        transport.raise_for_status(response, "GET", "doc")
        mode = transport.attributes(response).get("aiMode")
        return mode if mode in KNOWN_MODES else AI_MODE_OFF

    async def opted_out(self, doc_id: str) -> FrozenSet[str]:
        if not doc_id or not _RECORD_ID.fullmatch(doc_id):
            raise ValueError("A doc id must be a Gaia record id")
        people: set = set()
        query = f"((Docaioptout.docId : {doc_id}))"
        for page in range(1, MAX_PAGES + 1):
            params = {"query": query, "limit": str(PAGE_SIZE), "page": str(page)}
            response = await transport.send(self._http, self._auth, "GET", OPT_OUT_RESOURCE, params=params)
            transport.raise_for_status(response, "GET", OPT_OUT_RESOURCE)
            rows = _rows(response)
            if not rows:
                return frozenset(people)
            for row in rows:
                user_id = row.get("userId")
                if not isinstance(user_id, str) or not user_id:
                    raise GaiaUnavailable("Gaia's opt-out list holds a row without a userId", response.status_code)
                people.add(user_id)
        # Never act on a partial list: an opt-out past the last page read would be ignored.
        raise GaiaUnavailable(f"Gaia's opt-out list for the doc runs past {MAX_PAGES} pages")


def _rows(response: httpx.Response) -> List[dict]:
    """The attributes of each row in a JSON:API list reply; a reply that is not one is Gaia's fault."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    # An empty list may come back without `data` at all (Gaia's extractData builds it only from rows).
    data = payload.get("data", []) if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise GaiaUnavailable(f"Gaia answered {response.status_code} without a {OPT_OUT_RESOURCE} list",
                              response.status_code)
    return [item.get("attributes") if isinstance(item, dict) and isinstance(item.get("attributes"), dict) else {}
            for item in data]
