"""Stable loopback Gateway for named mlxctl Inference Services."""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

RouteState = Literal["ready", "stopped", "unavailable"]
_REQUEST_HEADER_ALLOWLIST = frozenset(
    {"accept", "content-type", "user-agent", "x-request-id"}
)
_RESPONSE_HEADER_ALLOWLIST = frozenset(
    {"cache-control", "content-type", "x-request-id"}
)
DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
DEFAULT_UPSTREAM_RESPONSE_TIMEOUT = 30.0
# A request never changes what a server has loaded.
_LOAD_SELECTORS = ("adapters", "adapter", "adapter_path", "draft_model")
_SSE_BOUNDARY = re.compile(rb"\r\n\r\n|\n\n|\r\r")
_TERMINAL_RESPONSE_EVENTS = frozenset(
    {"response.completed", "response.failed", "response.incomplete"}
)
_ERROR_EVENTS = frozenset({"error", "response.failed"})


@dataclass(frozen=True, slots=True)
class GatewayRoute:
    """A public service identity and its current private routing state."""

    service: str
    state: RouteState
    endpoint: str | None = None
    model: str | None = None
    runtime: str | None = None
    # The model the runtime server was launched with. Clients never see it.
    launched_model: str | None = None


@dataclass(frozen=True, slots=True)
class GatewayRequestProfile:
    """A client workload profile enforced before an upstream request."""

    service: str
    parameters: Mapping[str, object]


class GatewayRouteResolver(Protocol):
    """Resolve current Gateway Routes without exposing arbitrary destinations."""

    def list_routes(self) -> Iterable[GatewayRoute] | Any: ...

    def resolve(self, service: str) -> GatewayRoute | None | Any: ...


class GatewayActivity(Protocol):
    """Track in-flight work so pressure policy never evicts a busy service."""

    def begin(self, service: str) -> bool: ...

    def end(self, service: str) -> None: ...


class _UpstreamStreamingResponse(StreamingResponse):
    """Streaming response that closes upstream even when downstream send fails."""

    def __init__(
        self,
        upstream: httpx.Response,
        *,
        service: str,
        launched_model: str,
        on_close: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        self._upstream = upstream
        self._on_close = on_close
        media_type = upstream.headers.get("content-type", "").partition(";")[0]
        media_type = media_type.strip().lower()
        if media_type == "text/event-stream":
            body = _iter_sse_events(upstream, service, launched_model)
        elif media_type == "application/json" or not upstream.is_success:
            body = _iter_whole_body(upstream, service, launched_model)
        else:
            body = upstream.aiter_bytes()
        super().__init__(body, **kwargs)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._upstream.aclose()
            finally:
                if self._on_close is not None:
                    self._on_close()
                    self._on_close = None


async def _iter_sse_events(
    upstream: httpx.Response, service: str, launched_model: str
) -> AsyncIterator[bytes]:
    """Forward each event once complete, and stop after the terminal event."""

    pending = bytearray()
    async for chunk in upstream.aiter_bytes():
        # A separator may straddle chunks, so look back by its length less one.
        scan_from = max(0, len(pending) - 3)
        pending.extend(chunk)
        output = bytearray()
        terminal = False
        while (boundary := _SSE_BOUNDARY.search(pending, scan_from)) is not None:
            separator = boundary.group()
            event, is_terminal = _name_service_in_sse_event(
                bytes(pending[: boundary.start()]),
                service,
                launched_model,
                is_error=not upstream.is_success,
                line_ending=separator[: len(separator) // 2],
            )
            output += event + separator
            terminal = terminal or is_terminal
            del pending[: boundary.end()]
            scan_from = 0
        if output:
            yield bytes(output)
        if terminal:
            return
    if pending:
        event, _terminal = _name_service_in_sse_event(
            bytes(pending),
            service,
            launched_model,
            is_error=not upstream.is_success,
            line_ending=b"\n",
        )
        yield event


def _name_service_in_sse_event(
    event: bytes,
    service: str,
    launched_model: str,
    *,
    is_error: bool,
    line_ending: bytes,
) -> tuple[bytes, bool]:
    """Return the event naming the service, and whether it ends the stream."""

    event_name = ""
    data_lines: list[bytes] = []
    other_lines: list[bytes] = []
    for line in event.splitlines():
        field, _separator, value = line.partition(b":")
        if field == b"data":
            data_lines.append(value.removeprefix(b" "))
            continue
        other_lines.append(line)
        if field == b"event":
            event_name = value.strip().decode("utf-8", errors="replace")
    data = b"\n".join(data_lines).strip()
    reply = _name_service_in_reply(
        data, service, launched_model, is_error=is_error, event_name=event_name
    )
    terminal = reply.is_terminal or data == b"[DONE]"
    lines = other_lines
    if reply.is_error:
        lines = [_replace_model_bytes(line, service, launched_model) for line in lines]
    if reply.data == data and lines == other_lines:
        return event, terminal
    if data_lines:
        lines = [*lines, *(b"data: " + line for line in reply.data.split(b"\n"))]
    return line_ending.join(lines), terminal


async def _iter_whole_body(
    upstream: httpx.Response, service: str, launched_model: str
) -> AsyncIterator[bytes]:
    """Forward one JSON document or error body, naming the service."""

    body = b"".join([chunk async for chunk in upstream.aiter_bytes()])
    yield _name_service_in_reply(
        body, service, launched_model, is_error=not upstream.is_success
    ).data


class _NamedReply(NamedTuple):
    """A reply body or event data that names the service."""

    data: bytes
    is_error: bool
    is_terminal: bool


def _name_service_in_reply(
    data: bytes,
    service: str,
    launched_model: str,
    *,
    is_error: bool,
    event_name: str = "",
) -> _NamedReply:
    """Name the service in `model` fields, and throughout an error.

    `is_error` says whether the HTTP status already marks the reply as an error.
    Data that needs no change is returned as it came.
    """

    is_error = is_error or event_name in _ERROR_EVENTS
    is_terminal = event_name in _TERMINAL_RESPONSE_EVENTS
    try:
        payload = json.loads(data)
        changed = False
        if isinstance(payload, dict):
            kind = str(payload.get("type"))
            is_terminal = is_terminal or kind in _TERMINAL_RESPONSE_EVENTS
            is_error = is_error or kind in _ERROR_EVENTS or _reports_failure(payload)
            changed = _name_service(payload, service)
        if is_error:
            renamed = _replace_model(payload, service, launched_model)
            changed = changed or renamed != payload
            payload = renamed
        if changed:
            data = _json_bytes(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        if is_error:
            data = _replace_model_bytes(data, service, launched_model)
    except (ValueError, RecursionError):
        # Python refuses very long integers and very deep nesting. The fields
        # cannot be told apart here, so replace the model wherever it appears.
        data = _replace_model_bytes(data, service, launched_model)
    return _NamedReply(data, is_error, is_terminal)


def _reports_failure(payload: dict[str, Any]) -> bool:
    """Return whether a reply, or the response in an event, failed."""

    return any(
        isinstance(item, dict)
        and (item.get("error") is not None or item.get("status") == "failed")
        for item in (payload, payload.get("response"))
    )


def _replace_model(value: Any, service: str, launched_model: str) -> Any:
    """Replace the launched model in every string of a parsed error."""

    match value:
        case str():
            for form in _model_forms(launched_model):
                value = value.replace(form, service)
            return value
        case list():
            return [_replace_model(item, service, launched_model) for item in value]
        case dict():
            return {
                _replace_model(key, service, launched_model): _replace_model(
                    item, service, launched_model
                )
                for key, item in value.items()
            }
        case _:
            return value


def _replace_model_bytes(text: bytes, service: str, launched_model: str) -> bytes:
    """Replace the launched model in text that cannot be handled as JSON."""

    for form in _model_forms(launched_model):
        text = text.replace(form.encode(), service.encode())
    return text


def _model_forms(launched_model: str) -> tuple[str, ...]:
    """Return the model as plain text and as it reads inside a JSON string."""

    # Escaped forms come first: they can contain the plain one.
    return (
        json.dumps(launched_model)[1:-1],
        json.dumps(launched_model, ensure_ascii=False)[1:-1],
        launched_model,
    )


def _name_service(payload: dict[str, Any], service: str) -> bool:
    """Put the service's name in the model fields of a response or event."""

    changed = False
    for item in (payload, payload.get("response")):
        if isinstance(item, dict) and isinstance(item.get("model"), str):
            changed = changed or item["model"] != service
            item["model"] = service
    return changed


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode()


def validate_loopback_bind(host: str) -> str:
    """Validate a literal IP address as loopback-only Gateway bind state."""

    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError(
            "Gateway bind host must be a literal loopback IP address."
        ) from error
    if not address.is_loopback:
        raise ValueError("Gateway bind host must be a loopback IP address.")
    return host


def create_gateway(
    route_resolver: GatewayRouteResolver,
    *,
    bind_host: str = "127.0.0.1",
    client_factory: Callable[[], Any] | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    upstream_response_timeout: float = DEFAULT_UPSTREAM_RESPONSE_TIMEOUT,
    activity: GatewayActivity | None = None,
    authenticate: Callable[[str | None], bool] | None = None,
    profile_resolver: Callable[[str, str], GatewayRequestProfile | None | Any]
    | None = None,
) -> Starlette:
    """Build the ASGI Gateway using injected route and HTTP client boundaries."""

    validate_loopback_bind(bind_host)
    if max_request_bytes <= 0 or upstream_response_timeout <= 0:
        raise ValueError("Gateway request limits must be positive.")
    make_client = client_factory or (
        lambda: httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=10.0,
                read=None,
                write=30.0,
                pool=5.0,
            ),
            trust_env=False,
        )
    )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[Mapping[str, Any], None]:
        async with make_client() as client:
            yield {"http_client": client}

    async def models(request: Request) -> JSONResponse:
        denied = _authenticate(request, authenticate)
        if denied is not None:
            return denied
        routes = await _await_if_needed(route_resolver.list_routes())
        data = []
        for route in sorted(routes, key=lambda item: item.service):
            item: dict[str, Any] = {
                "id": route.service,
                "object": "model",
                "created": 0,
                "owned_by": "mlxctl",
                "status": route.state,
            }
            if route.model is not None:
                item["model"] = route.model
            if route.runtime is not None:
                item["runtime"] = route.runtime
            data.append(item)
        return JSONResponse({"object": "list", "data": data})

    async def proxy(request: Request) -> JSONResponse | StreamingResponse:
        denied = _authenticate(request, authenticate)
        if denied is not None:
            return denied
        media_type = request.headers.get("content-type", "").partition(";")[0]
        if media_type.strip().lower() != "application/json":
            return _error_response(
                415,
                "unsupported_media_type",
                "The Gateway accepts application/json request bodies only.",
                action="Set Content-Type to application/json and retry.",
            )
        if not _origin_is_allowed(request.headers.get("origin")):
            return _error_response(
                403,
                "origin_not_allowed",
                "Browser requests must originate from a loopback HTTP origin.",
                action="Use a native local client or a loopback-hosted application.",
            )
        try:
            body = await _read_limited_body(request, max_request_bytes)
            payload = json.loads(body)
        except RequestTooLarge:
            return _error_response(
                413,
                "request_too_large",
                f"The request exceeds the {max_request_bytes}-byte Gateway limit.",
                action="Reduce the request size and retry.",
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _error_response(
                400,
                "invalid_json",
                "The request body must be a JSON object.",
                action="Send a valid OpenAI-compatible JSON request.",
            )
        if not isinstance(payload, dict):
            return _error_response(
                400,
                "invalid_json",
                "The request body must be a JSON object.",
                action="Send a valid OpenAI-compatible JSON request.",
            )
        service = payload.get("model")
        if not isinstance(service, str) or not service:
            return _error_response(
                400,
                "model_required",
                "The model field must name an Inference Service.",
                action="Set model to a service shown by mlxctl service list.",
                parameter="model",
            )

        for selector in _LOAD_SELECTORS:
            if payload.pop(selector, None) is not None:
                return _error_response(
                    400,
                    "load_selector_not_allowed",
                    f"The Gateway does not accept the {selector} field: a request never changes what a server has loaded.",
                    action=f"Remove {selector} and retry.",
                    parameter=selector,
                )

        route = await _await_if_needed(route_resolver.resolve(service))
        if route is None:
            return _error_response(
                404,
                "service_not_found",
                f"Inference Service {service!r} is not configured.",
                action="Run mlxctl service list to choose a configured service.",
                parameter="model",
            )
        if route.state == "stopped":
            return _error_response(
                409,
                "service_stopped",
                f"Inference Service {service!r} is stopped; requests never start services implicitly.",
                action=f"Run mlxctl service start {service} and retry the request.",
                parameter="model",
            )
        if route.state != "ready" or route.endpoint is None:
            return _error_response(
                503,
                "service_unavailable",
                f"Inference Service {service!r} is not ready.",
                action=f"Run mlxctl service inspect {service} for diagnostics.",
                parameter="model",
                retryable=True,
            )
        if route.launched_model is None:
            return _error_response(
                503,
                "launched_model_unknown",
                f"Inference Service {service!r} was started by an mlxctl version that did not record its launched model.",
                action=f"Run mlxctl service stop {service}, then mlxctl service start {service}, and retry.",
                parameter="model",
            )
        client_name = request.path_params.get("client")
        profile_name = request.path_params.get("profile")
        if client_name is not None and profile_name is not None:
            profile = (
                None
                if profile_resolver is None
                else await _await_if_needed(
                    profile_resolver(str(client_name), str(profile_name))
                )
            )
            if profile is None:
                return _error_response(
                    404,
                    "profile_not_found",
                    f"Client generation profile {client_name}/{profile_name} is not configured.",
                    action="Reconfigure the client with mlxctl and retry.",
                    parameter="profile",
                )
            if profile.service != service:
                return _error_response(
                    400,
                    "profile_service_mismatch",
                    f"Client generation profile {client_name}/{profile_name} targets {profile.service!r}, not {service!r}.",
                    action=f"Set model to {profile.service!r} and retry.",
                    parameter="model",
                )
            payload = _apply_request_profile(
                payload,
                profile.parameters,
                responses=request.url.path.endswith("/responses"),
            )
        body = _json_bytes({**payload, "model": route.launched_model})
        try:
            origin = _validated_upstream_origin(route.endpoint)
        except ValueError:
            return _error_response(
                502,
                "invalid_upstream_endpoint",
                f"Inference Service {service!r} has an invalid private Upstream Endpoint.",
                action=f"Run mlxctl service inspect {service} and restart the service.",
                parameter="model",
            )

        admitted = activity is None or activity.begin(service)
        if not admitted:
            return _error_response(
                429,
                "service_busy",
                f"Inference Service {service!r} has reached its concurrent request limit.",
                action="Wait for an active request to finish and retry.",
                parameter="model",
                retryable=True,
            )

        client = request.state.http_client
        upstream_request = client.build_request(
            request.method,
            f"{origin}{_upstream_path(request.url.path)}",
            content=body,
            headers={
                **{
                    name: value
                    for name, value in request.headers.items()
                    if name.lower() in _REQUEST_HEADER_ALLOWLIST
                },
                "content-type": "application/json",
                "accept-encoding": "identity",
            },
            params=request.query_params,
        )
        try:
            upstream = await asyncio.wait_for(
                client.send(upstream_request, stream=True),
                timeout=upstream_response_timeout,
            )
        except (TimeoutError, httpx.HTTPError, OSError):
            if activity is not None:
                activity.end(service)
            return _error_response(
                502,
                "upstream_unavailable",
                f"Inference Service {service!r} could not accept the request.",
                action=f"Run mlxctl service inspect {service} and retry.",
                parameter="model",
                retryable=True,
            )
        except BaseException:
            if activity is not None:
                activity.end(service)
            raise

        return _UpstreamStreamingResponse(
            upstream,
            service=service,
            launched_model=route.launched_model,
            on_close=(lambda: activity.end(service)) if activity is not None else None,
            status_code=upstream.status_code,
            headers={
                name: value
                for name, value in upstream.headers.items()
                if name.lower() in _RESPONSE_HEADER_ALLOWLIST
            },
        )

    return Starlette(
        routes=[
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/chat/completions", proxy, methods=["POST"]),
            Route("/v1/responses", proxy, methods=["POST"]),
            Route(
                "/clients/{client}/profiles/{profile}/v1/models",
                models,
                methods=["GET"],
            ),
            Route(
                "/clients/{client}/profiles/{profile}/v1/chat/completions",
                proxy,
                methods=["POST"],
            ),
            Route(
                "/clients/{client}/profiles/{profile}/v1/responses",
                proxy,
                methods=["POST"],
            ),
        ],
        lifespan=lifespan,
    )


def _upstream_path(path: str) -> str:
    marker = "/v1/"
    _prefix, separator, suffix = path.rpartition(marker)
    if not separator:
        raise ValueError("Gateway route lacks an OpenAI-compatible path")
    return marker + suffix


def _apply_request_profile(
    payload: Mapping[str, object],
    parameters: Mapping[str, object],
    *,
    responses: bool,
) -> dict[str, object]:
    result = dict(payload)
    supported = (
        {"temperature", "top_p", "top_k"}
        if responses
        else {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
            "max_tokens",
        }
    )
    for key in supported:
        if key in parameters:
            result[key] = parameters[key]
    template_parameters = {
        key: parameters[key]
        for key in ("enable_thinking", "preserve_thinking")
        if key in parameters
    }
    if template_parameters:
        raw_kwargs = result.get("chat_template_kwargs", {})
        kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, Mapping) else {}
        kwargs.update(template_parameters)
        result["chat_template_kwargs"] = kwargs
    return result


class RequestTooLarge(ValueError):
    """The Gateway request exceeded its configured body limit."""


async def _read_limited_body(request: Request, limit: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > limit:
                raise RequestTooLarge
        except ValueError as error:
            raise RequestTooLarge from error
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise RequestTooLarge
        body.extend(chunk)
    return bytes(body)


def _validated_upstream_origin(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.hostname is None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Upstream Endpoint must be a loopback HTTP origin.")
    try:
        address = ipaddress.ip_address(parsed.hostname)
        port = parsed.port
    except ValueError as error:
        raise ValueError("Upstream Endpoint must be a loopback HTTP origin.") from error
    if not address.is_loopback or port is None:
        raise ValueError("Upstream Endpoint must be a loopback HTTP origin.")
    return endpoint.rstrip("/")


def _origin_is_allowed(origin: str | None) -> bool:
    if origin is None:
        return True
    parsed = urlsplit(origin)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.hostname is None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        return False
    try:
        return ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def _authenticate(
    request: Request, authenticate: Callable[[str | None], bool] | None
) -> JSONResponse | None:
    if authenticate is None or authenticate(request.headers.get("authorization")):
        return None
    response = _error_response(
        401,
        "authentication_required",
        "The Gateway requires its private bearer credential.",
        action="Configure the client through mlxctl or read the credential location with mlxctl gateway inspect.",
    )
    response.headers["www-authenticate"] = "Bearer"
    return response


async def _await_if_needed(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    action: str,
    parameter: str | None = None,
    retryable: bool = False,
) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": "mlxctl_gateway_error",
                "param": parameter,
                "code": code,
                "action": action,
                "retryable": retryable,
            }
        },
        status_code=status_code,
    )
