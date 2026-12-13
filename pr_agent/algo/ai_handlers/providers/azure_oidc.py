"""Resolve a captured Azure OIDC environment selector for a chat attempt."""

from __future__ import annotations

import json
import os
import re
from asyncio import AbstractEventLoop, CancelledError, Task, get_running_loop, shield, wrap_future
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Hashable
from concurrent.futures import Future
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from threading import Lock
from time import monotonic
from weakref import ref

import httpx
from openai import APIError, APIStatusError, APITimeoutError, AuthenticationError, BadRequestError
from pydantic import SecretStr

from pr_agent.algo.ai_handlers.completion_errors import AzureOIDCTransportError

_DEFAULT_AUTHORITY = "https://login.microsoftonline.com"
_DEFAULT_SCOPE = "https://cognitiveservices.azure.com/.default"
_ENV_SELECTOR = "oidc/env/"
_SDK_AUTH_TTL_SECONDS = 3600
_MAX_CACHED_TOKENS = 200
_MAX_EXCHANGE_FLIGHTS = 128
# Credential rejections recognized by the pinned Entra exchange.
_ENTRA_CREDENTIAL_CODES = frozenset({
    "50012", "50013", "50027", "50034", "50053", "50055", "50057", "50059", "50076", "50079", "50126", "50128",
    "53003", "65001", "70001", "70002", "70011", "70021", "70025", "70052", "90002", "90094", "500011", "500014",
    "700016", "700023", "700024", "700025", "700027", "700211", "700213", "700223", "700238", "7000112", "7000215",
    "7000218", "7000222",
})
_ENTRA_ERROR_CODE = re.compile(r"\bAADSTS([0-9]{1,7})\b")


class _AzureTokenCache:
    def __init__(self):
        self._tokens: dict[Hashable, tuple[float, SecretStr]] = {}
        self._lock = Lock()

    def get(self, key: Hashable) -> str | None:
        with self._lock:
            entry = self._tokens.get(key)
            if entry is None:
                return None
            deadline, token = entry
            if monotonic() > deadline:
                del self._tokens[key]
                return None
            return token.get_secret_value()

    def set(self, key: Hashable, token: str, ttl: float) -> None:
        if not isfinite(ttl) or ttl <= 0:
            return
        with self._lock:
            if len(self._tokens) == _MAX_CACHED_TOKENS and key not in self._tokens:
                earliest = min(self._tokens, key=lambda cached_key: self._tokens[cached_key][0])
                del self._tokens[earliest]
            self._tokens[key] = (monotonic() + ttl, SecretStr(token))


_sdk_auth = _AzureTokenCache()
_exchange_tokens = _AzureTokenCache()


@dataclass(frozen=True, slots=True)
class _ExchangeFailure:
    request: httpx.Request
    status_code: int | None = None
    transport_error: type[APIError] | None = None

    def error(self) -> APIError:
        message = "Azure OIDC token exchange failed"
        if self.transport_error is not None:
            return self.transport_error(request=self.request)
        if self.status_code is None:
            return APIError(message, request=self.request, body=None)
        error_type = {400: BadRequestError, 401: AuthenticationError, 422: BadRequestError}.get(
            self.status_code, APIStatusError,
        )
        return error_type(message, response=httpx.Response(self.status_code, request=self.request), body=None)


_ExchangeResult = SecretStr | _ExchangeFailure
_FlightResult = _ExchangeResult | None


@dataclass(slots=True, repr=False)
class _ExchangeFlight:
    loop: AbstractEventLoop
    number: int
    can_retry: bool
    result: Future[_FlightResult]
    task: Task[_ExchangeResult] | None = None


@dataclass(slots=True)
class _ExchangeState:
    number: int = 0
    failed: bool = False
    active: _ExchangeFlight | None = None


class _ExchangeFlights:
    def __init__(self):
        self._states: OrderedDict[str, _ExchangeState] = OrderedDict()
        self._lock = Lock()

    def _state(self, key: str) -> _ExchangeState | None:
        if key not in self._states and len(self._states) == _MAX_EXCHANGE_FLIGHTS:
            idle = next((name for name, state in self._states.items() if state.active is None), None)
            if idle is None:
                return None
            del self._states[idle]
        state = self._states.setdefault(key, _ExchangeState())
        self._states.move_to_end(key)
        return state

    def _finish(self, state: _ExchangeState, flight: _ExchangeFlight, task: Task[_ExchangeResult]) -> None:
        try:
            result: _FlightResult = task.result()
        except BaseException:
            # Only the initiating caller receives an unexpected producer exception.
            result = None
        with self._lock:
            state.active = None
            state.failed = result is not None and not isinstance(result, SecretStr)
            flight.task = None
        flight.result.set_result(result)

    async def run(
        self, key: str, exchange: Callable[[], Coroutine[None, None, _ExchangeResult]], defer_cancellation: bool = True,
    ) -> str:
        loop = get_running_loop()
        independent = None
        retry_for: tuple[int, _ExchangeFailure] | None = None
        while True:
            with self._lock:
                token = _exchange_tokens.get(key)
                if token is not None:
                    return token
                state = self._state(key)
                lead = state is not None and state.active is None
                if state is not None and state.active is None:
                    if retry_for is not None and state.number > retry_for[0] and state.failed:
                        raise retry_for[1].error()
                    state.number += 1
                    state.active = _ExchangeFlight(loop, state.number, not state.failed, Future())
                flight = state.active if state is not None else None
            if flight is None:
                direct = await exchange()
                if isinstance(direct, _ExchangeFailure):
                    raise direct.error()
                return direct.get_secret_value()
            producer = None
            if lead and state is not None:
                producer = loop.create_task(exchange())
                flight.task = producer
                producer.add_done_callback(lambda task, active=flight, owner=state: self._finish(owner, active, task))
            result = wrap_future(flight.result)
            try:
                outcome = await shield(result)
            except CancelledError:
                # The initiating loop must stay alive until its shared POST finishes.
                while lead and defer_cancellation and not result.done():
                    try:
                        await shield(result)
                    except CancelledError:
                        continue
                raise
            if isinstance(outcome, SecretStr):
                return outcome.get_secret_value()
            if outcome is None:
                if producer is not None and not producer.cancelled():
                    producer.result()
                # A stopped producer loop cannot cancel callers on another loop.
                continue
            if independent is None:
                # Native callers on the same loop each have a turn after a failed POST.
                independent = flight.loop is loop
            if lead or (not independent and (retry_for is not None or not flight.can_retry)):
                raise outcome.error()
            if not independent:
                retry_for = (flight.number, outcome)


_exchange_flights = _ExchangeFlights()


def _identity_digest(*parts: str | None) -> str:
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class AzureOIDCExchange:
    """Captured identity and authority, with the exchange timeout set on its own HTTP client."""

    client_id: str | None
    tenant_id: str | None
    authority: str | None
    scope: str | None
    http_client_factory: Callable[[], httpx.AsyncClient]

    async def resolve_for_sdk(self, selector: str, *, base_url: str, api_version: str, api_key: str) -> str:
        # The legacy SDK reuses its resolved auth before reading the live assertion.
        sdk_key = (ref(get_running_loop()), _identity_digest(
            base_url, api_version, api_key or None, selector,
            self.tenant_id, self.client_id, self.authority, self.scope,
        ))
        token = _sdk_auth.get(sdk_key)
        if token is None:
            token = await self.resolve(selector)
            _sdk_auth.set(sdk_key, token, _SDK_AUTH_TTL_SECONDS)
        return token

    async def resolve(self, selector: str, *, defer_cancellation: bool = True) -> str:
        if not selector.startswith(_ENV_SELECTOR):
            raise ValueError("Azure chat supports an OIDC environment variable selector")
        if self.client_id is None or self.tenant_id is None:
            raise ValueError("Azure OIDC requires captured client and tenant identifiers")
        assertion = os.getenv(selector.removeprefix(_ENV_SELECTOR))
        if assertion is None:
            raise ValueError("Azure OIDC assertion is unavailable")

        authority = _DEFAULT_AUTHORITY if self.authority is None else self.authority
        scope = _DEFAULT_SCOPE if self.scope is None else self.scope
        # Entra tokens are reusable across SDK identities for the same assertion and effective scope.
        exchange_key = _identity_digest(authority, self.tenant_id, self.client_id, scope, assertion)

        async def exchange() -> _ExchangeResult:
            resolved = await self._exchange(authority, scope, assertion)
            if isinstance(resolved, _ExchangeFailure):
                return resolved
            token, ttl = resolved
            _exchange_tokens.set(exchange_key, token, ttl)
            return SecretStr(token)

        return await _exchange_flights.run(exchange_key, exchange, defer_cancellation)

    async def _exchange(self, authority: str, scope: str, assertion: str) -> tuple[str, float] | _ExchangeFailure:
        request = httpx.Request("POST", f"{authority}/{self.tenant_id}/oauth2/v2.0/token")
        error_type = None
        async with self.http_client_factory() as client:
            try:
                exchange_request = client.build_request("POST", request.url, data={
                    "client_id": self.client_id,
                    "grant_type": "client_credentials",
                    "scope": scope,
                    "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                    "client_assertion": assertion,
                })
                for name in ("authorization", "proxy-authorization", "api-key", "cookie"):
                    exchange_request.headers.pop(name, None)
                response = await client.send(exchange_request, auth=None, follow_redirects=False)
            except httpx.TimeoutException:
                response, error_type = None, APITimeoutError
            except httpx.TransportError:
                response, error_type = None, AzureOIDCTransportError
            except httpx.HTTPError:
                response = None

        # Do not retain the transport exception, whose request includes the assertion.
        if response is None:
            return _ExchangeFailure(request, transport_error=error_type)

        status_code = response.status_code
        if status_code == 400:
            code = _ENTRA_ERROR_CODE.search(response.text)
            if code is not None and code[1] in _ENTRA_CREDENTIAL_CODES:
                status_code = 401
        if status_code == 408:
            return _ExchangeFailure(request, transport_error=APITimeoutError)
        if status_code == 200:
            try:
                payload = response.json()
            except (ValueError, RecursionError):
                return _ExchangeFailure(request)
            if not isinstance(payload, dict):
                return _ExchangeFailure(request)
            if payload.get("expires_in") is not None:
                token = payload.get("access_token")
                if token is not None and not isinstance(token, str):
                    return _ExchangeFailure(request)
                if token:
                    try:
                        return token, float(payload["expires_in"])
                    except (ValueError, TypeError, OverflowError):
                        # A successful exchange can still be used if its expiry cannot be cached.
                        return token, 0
            status_code = 422

        return _ExchangeFailure(request, status_code)
