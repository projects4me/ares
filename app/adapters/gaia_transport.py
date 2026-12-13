"""
The HTTP transport the Gaia gateways share: an authenticated JSON:API request to
/api/v1/<path>, signing in again and retrying once on a 401, and the mapping of a
failed reply onto the errors in gaia_errors.

Whose token goes out is the GaiaAuth it is given: the ares service client's, or an
agent's delegated token (GaiaAuth.for_agent). Tokens never appear in an error.
Each request carries a child traceparent of the current trace, when there is one.
"""

import os

import httpx

from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_errors import GaiaAuthError, GaiaRequestRejected, GaiaUnavailable
from app.telemetry import trace_context

API_PREFIX = "/api/v1/"
DEFAULT_TIMEOUT_SECONDS = 10.0


async def send(http: httpx.AsyncClient, auth: GaiaAuth, method: str, path: str, **kwargs) -> httpx.Response:
    """Send the request with auth's token; on a 401 sign in again once and retry."""
    url = auth.base_url + API_PREFIX + path
    token = await auth.token()
    response = await _request(http, method, url, token, **kwargs)
    if response.status_code == 401:
        # The token expired or was revoked: sign in again once and retry.
        await auth.invalidate(token)
        token = await auth.token()
        response = await _request(http, method, url, token, **kwargs)
        if response.status_code == 401:
            # Refused again: drop this token too, so the next call does not start with it.
            await auth.invalidate(token)
    return response


async def _request(http: httpx.AsyncClient, method: str, url: str, token: str, **kwargs) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.api+json",
               **trace_context.outbound_headers()}
    try:
        return await http.request(method, url, headers=headers, **kwargs)
    except httpx.HTTPError as e:
        raise GaiaUnavailable(f"Gaia {method} {_safe_path(url)} failed: {type(e).__name__}") from None


def _safe_path(url: str) -> str:
    return url.split(API_PREFIX, 1)[-1]


def raise_for_status(response: httpx.Response, method: str, resource: str) -> None:
    """Raise the gaia_errors error for a 4xx/5xx reply: 401/403 auth, 5xx unavailable, other 4xx rejected."""
    status = response.status_code
    if status < 400:
        return
    message = f"Gaia {method} {resource} returned {status}: {error_detail(response)}"
    if status in (401, 403):
        raise GaiaAuthError(message, status)
    if status >= 500:
        raise GaiaUnavailable(message, status)
    raise GaiaRequestRejected(message, status)


def attributes(response: httpx.Response) -> dict:
    """The attributes of a JSON:API reply's data; a reply that is not JSON:API is Gaia's fault."""
    try:
        data = response.json().get("data") or {}
    except (ValueError, AttributeError):
        # A malformed success reply is a fault on Gaia's side, not a refusal.
        raise GaiaUnavailable(f"Gaia answered {response.status_code} without a JSON:API document",
                              response.status_code)
    found = data.get("attributes") if isinstance(data, dict) else None
    return found if isinstance(found, dict) else {}


def error_detail(response: httpx.Response) -> str:
    """Gaia's own error message, cut to 300 characters."""
    try:
        payload = response.json()
    except ValueError:
        return "no JSON reply"
    if isinstance(payload, dict):
        errors = payload.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            first = errors[0]
            return str(first.get("detail") or first.get("title") or first)[:300]
        return str(payload.get("message") or payload.get("error") or payload)[:300]
    return str(payload)[:300]


def timeout_from_env() -> float:
    """GAIA_TIMEOUT_SECONDS, or 10 seconds when it is unset or not a positive number."""
    try:
        value = float(os.getenv("GAIA_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS
