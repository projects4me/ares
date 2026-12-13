"""
Gaia sign-in for Ares: the OAuth client_credentials grant as the `ares` service client, or
the agent-delegation grant (Gaia RBAC D-067) for a token acting as one agent.

Configured from env only (a Gaia service client, Gaia D-065/D-066):
- GAIA_URL: Gaia's base URL, e.g. https://api.local-projects4.me
- GAIA_CLIENT_ID, GAIA_CLIENT_SECRET: the ares Serviceclient's OAuth credentials

The secret is never logged, never put in an error message and never shown by repr().
"""

import asyncio
import logging
import os
import time
from typing import Dict, Optional

import httpx

from app.adapters.gaia_errors import GaiaAuthError, GaiaConfigError, GaiaUnavailable
from app.telemetry import trace_context

logger = logging.getLogger(__name__)

TOKEN_PATH = "/api/v1/token"
CLIENT_CREDENTIALS_GRANT = "client_credentials"
AGENT_DELEGATION_GRANT = "urn:projects4me:params:oauth:grant-type:agent-delegation"
# Sign in again this long before the token expires, so a request never goes out with a token about to lapse.
REFRESH_MARGIN_SECONDS = 60
DEFAULT_LIFETIME_SECONDS = 3600


class GaiaAuth:
    """Owns one Gaia token: signs in, caches the token and signs in again before expiry or after a 401.

    Without grant_params it is the ares service token (client_credentials); for_agent() gives the
    token acting as one agent (agent delegation), signed in with the same ares credentials."""

    def __init__(self, http: httpx.AsyncClient, base_url: str, client_id: str, client_secret: str,
                 clock=time.monotonic, grant_params: Optional[Dict[str, str]] = None):
        self._http = http
        self._base_url = (base_url or "").rstrip("/")
        self._client_id = client_id or ""
        self._client_secret = client_secret or ""
        self._clock = clock
        self._grant_params = dict(grant_params or {"grant_type": CLIENT_CREDENTIALS_GRANT})
        self._token: Optional[str] = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    @classmethod
    def from_env(cls, http: httpx.AsyncClient) -> "GaiaAuth":
        return cls(http, os.getenv("GAIA_URL", ""), os.getenv("GAIA_CLIENT_ID", ""),
                   os.getenv("GAIA_CLIENT_SECRET", ""))

    @property
    def base_url(self) -> str:
        return self._base_url

    def __repr__(self) -> str:
        return f"GaiaAuth(base_url={self._base_url!r}, client_id={self._client_id!r})"

    def for_agent(self, agent_id: str, scope: str) -> "GaiaAuth":
        """The sign-in for a token acting as this agent, limited to scope (Gaia RBAC D-067).

        Gaia grants it only when the ares client holds agent.delegate, may act for the agent (D-073)
        and the agent's delegationScopes cover scope."""
        if not agent_id:
            raise ValueError("An agent id is required")
        return GaiaAuth(self._http, self._base_url, self._client_id, self._client_secret, self._clock,
                        {"grant_type": AGENT_DELEGATION_GRANT, "agent_id": agent_id, "scope": scope})

    async def token(self) -> str:
        """A valid access token, signing in when there is none or it is about to expire."""
        async with self._lock:
            if self._token is None or self._clock() >= self._expires_at:
                await self._sign_in()
            return self._token

    async def invalidate(self, token: str) -> None:
        """Drop the token Gaia refused (401), unless a concurrent request already replaced it."""
        async with self._lock:
            if self._token == token:
                self._token = None

    async def _sign_in(self) -> None:
        if not self._base_url or not self._client_id or not self._client_secret:
            raise GaiaConfigError("GAIA_URL, GAIA_CLIENT_ID and GAIA_CLIENT_SECRET must be set to sign in to Gaia")
        form = {**self._grant_params, "client_id": self._client_id, "client_secret": self._client_secret}
        try:
            response = await self._http.post(self._base_url + TOKEN_PATH, data=form,
                                             headers=trace_context.outbound_headers())
        except httpx.HTTPError as e:
            raise GaiaUnavailable(f"Gaia sign-in failed: {type(e).__name__}") from None
        if response.status_code >= 500 or response.status_code == 429:
            raise GaiaUnavailable(f"Gaia sign-in failed ({response.status_code})", response.status_code)
        payload = _json_or_empty(response)
        token = payload.get("access_token")
        if response.status_code != 200 or not token:
            # Only Gaia's error code: never the request, which holds the secret.
            reason = payload.get("error") or "no access token"
            raise GaiaAuthError(f"Gaia sign-in as {self._client_id} failed ({response.status_code}): {reason}",
                                response.status_code)
        lifetime = _lifetime(payload.get("expires_in"))
        self._token = token
        self._expires_at = self._clock() + max(lifetime - REFRESH_MARGIN_SECONDS, lifetime / 2)
        agent = self._grant_params.get("agent_id")
        logger.info("Signed in to Gaia as %s%s; the token is valid for %ss", self._client_id,
                    f" for agent {agent}" if agent else "", lifetime)


def _lifetime(expires_in) -> float:
    try:
        value = float(expires_in)
    except (TypeError, ValueError):
        return DEFAULT_LIFETIME_SECONDS
    return value if value > 0 else DEFAULT_LIFETIME_SECONDS


def _json_or_empty(response: httpx.Response) -> dict:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}
