from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from starlette.testclient import TestClient

from mlxctl.infrastructure.gateway import (
    GatewayRequestProfile,
    GatewayRoute,
    create_gateway,
    validate_loopback_bind,
)
from mlxctl.infrastructure.gateway_runtime import GatewayRuntime

LAUNCHED_MODEL = "/cache/models--example--model/snapshots/0123abcd"


def _ready_route(endpoint: str, *, service: str = "coding") -> GatewayRoute:
    return GatewayRoute(service, "ready", endpoint, launched_model=LAUNCHED_MODEL)


class FakeResolver:
    def __init__(self, routes: list[GatewayRoute]) -> None:
        self.routes = {route.service: route for route in routes}

    async def list_routes(self) -> list[GatewayRoute]:
        return list(self.routes.values())

    async def resolve(self, service: str) -> GatewayRoute | None:
        return self.routes.get(service)


class FakeActivity:
    def __init__(self) -> None:
        self.active: dict[str, int] = {}
        self.events: list[tuple[str, str]] = []

    def begin(self, service: str) -> bool:
        self.active[service] = self.active.get(service, 0) + 1
        self.events.append(("begin", service))
        return True

    def end(self, service: str) -> None:
        self.active[service] -= 1
        self.events.append(("end", service))


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False
        self.pulled = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.pulled += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class PostTerminalStream(ChunkStream):
    async def __aiter__(self):
        for chunk in self.chunks:
            self.pulled += 1
            yield chunk
        raise AssertionError("Gateway pulled the upstream after semantic completion")


class FakeUpstreamClient:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.responses: list[httpx.Response] = []
        self.entered = False
        self.closed = False

    async def __aenter__(self):
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        self.closed = True

    def build_request(self, method: str, url: str, **kwargs) -> httpx.Request:
        return httpx.Request(method, url, **kwargs)

    async def send(self, request: httpx.Request, *, stream: bool) -> httpx.Response:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("No fake upstream response was queued")
        response = self.responses.pop(0)
        response.request = request
        return response


class TestGateway:
    def test_gateway_requires_correct_bearer_for_models_and_inference(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=ChunkStream([b'{"id":"response-1"}']),
            )
        )
        app = create_gateway(
            resolver,
            client_factory=lambda: upstream,
            authenticate=lambda value: value == "Bearer private-token",
        )

        with TestClient(app) as client:
            missing = client.get("/v1/models")
            wrong = client.post(
                "/v1/responses",
                headers={"authorization": "Bearer wrong"},
                json={"model": "coding", "input": "hello"},
            )
            models = client.get(
                "/v1/models",
                headers={"authorization": "Bearer private-token"},
            )
            response = client.post(
                "/v1/responses",
                headers={"authorization": "Bearer private-token"},
                json={"model": "coding", "input": "hello"},
            )

        assert (missing.status_code, wrong.status_code) == (401, 401)
        assert missing.json()["error"]["code"] == "authentication_required"
        assert wrong.json()["error"]["code"] == "authentication_required"
        assert models.status_code == 200
        assert response.status_code == 200
        assert "authorization" not in upstream.requests[0].headers

    def test_bind_validation_accepts_only_literal_loopback_addresses(
        self, subtests: pytest.Subtests
    ) -> None:
        assert validate_loopback_bind("127.0.0.1") == "127.0.0.1"
        assert validate_loopback_bind("::1") == "::1"
        for unsafe in ("0.0.0.0", "::", "192.168.1.4", "localhost", "example.com"):
            with subtests.test(unsafe=unsafe), pytest.raises(ValueError):
                validate_loopback_bind(unsafe)

    def test_models_lists_service_routes_and_readiness_without_upstream_addresses(
        self,
    ) -> None:
        resolver = FakeResolver(
            [
                GatewayRoute(
                    service="coding",
                    state="ready",
                    endpoint="http://127.0.0.1:49152",
                    model="qwen-coder",
                    runtime="optiq@0.2.18",
                    launched_model=LAUNCHED_MODEL,
                ),
                GatewayRoute(
                    service="vision",
                    state="stopped",
                    model="qwen-vl",
                    runtime="mlx_vlm@0.3.3",
                ),
            ]
        )
        upstream = FakeUpstreamClient()
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            response = client.get("/v1/models")

        assert response.status_code == 200
        assert response.json() == {
            "object": "list",
            "data": [
                {
                    "id": "coding",
                    "object": "model",
                    "created": 0,
                    "owned_by": "mlxctl",
                    "status": "ready",
                    "model": "qwen-coder",
                    "runtime": "optiq@0.2.18",
                },
                {
                    "id": "vision",
                    "object": "model",
                    "created": 0,
                    "owned_by": "mlxctl",
                    "status": "stopped",
                    "model": "qwen-vl",
                    "runtime": "mlx_vlm@0.3.3",
                },
            ],
        }
        assert "49152" not in response.text
        assert LAUNCHED_MODEL not in response.text
        assert upstream.entered
        assert upstream.closed

    def test_chat_and_responses_route_by_service_and_send_the_launched_model(
        self,
    ) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        upstream.responses.extend(
            [
                httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=ChunkStream([b'{"id":"chat-1","object":"chat.completion"}']),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=ChunkStream([b'{"id":"resp-1","object":"response"}']),
                ),
            ]
        )
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            chat = client.post(
                "/v1/chat/completions",
                headers={"authorization": "Bearer local"},
                json={
                    "model": "coding",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            response = client.post(
                "/v1/responses",
                json={"model": "coding", "input": "hello"},
            )

        assert chat.status_code == 200
        assert chat.json()["id"] == "chat-1"
        assert response.status_code == 200
        assert response.json()["id"] == "resp-1"
        assert [request.url for request in upstream.requests] == [
            httpx.URL("http://127.0.0.1:49152/v1/chat/completions"),
            httpx.URL("http://127.0.0.1:49152/v1/responses"),
        ]
        assert "authorization" not in upstream.requests[0].headers
        assert [json.loads(request.content) for request in upstream.requests] == [
            {
                "model": LAUNCHED_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
            },
            {"model": LAUNCHED_MODEL, "input": "hello"},
        ]

    def test_profiled_endpoints_enforce_supported_generation_parameters(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        upstream.responses.extend(
            [
                httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=ChunkStream([b'{"id":"chat-profile"}']),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=ChunkStream([b'{"id":"responses-profile"}']),
                ),
            ]
        )
        profile = GatewayRequestProfile(
            service="coding",
            parameters={
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0,
                "enable_thinking": False,
            },
        )
        coding = GatewayRequestProfile(
            service="coding",
            parameters={
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
                "enable_thinking": True,
                "preserve_thinking": True,
            },
        )
        profiles = {
            ("hindsight", "retain"): profile,
            ("codex", "coding"): coding,
        }
        app = create_gateway(
            resolver,
            client_factory=lambda: upstream,
            profile_resolver=lambda client, name: profiles.get((client, name)),
        )

        with TestClient(app) as client:
            chat = client.post(
                "/clients/hindsight/profiles/retain/v1/chat/completions",
                json={
                    "model": "coding",
                    "messages": [{"role": "user", "content": "remember this"}],
                    "temperature": 0.0,
                    "top_p": 1.0,
                },
            )
            responses = client.post(
                "/clients/codex/profiles/coding/v1/responses",
                json={"model": "coding", "input": "fix this", "temperature": 0.0},
            )
            missing = client.post(
                "/clients/codex/profiles/missing/v1/responses",
                json={"model": "coding", "input": "fix this"},
            )

        assert (chat.status_code, responses.status_code) == (200, 200)
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "profile_not_found"
        chat_body = json.loads(upstream.requests[0].content)
        assert chat_body["model"] == LAUNCHED_MODEL
        assert {
            key: chat_body[key]
            for key in profile.parameters
            if key not in {"enable_thinking", "preserve_thinking"}
        } == {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        }
        assert chat_body["chat_template_kwargs"] == {"enable_thinking": False}
        responses_body = json.loads(upstream.requests[1].content)
        assert responses_body["model"] == LAUNCHED_MODEL
        assert responses_body["temperature"] == 0.6
        assert responses_body["top_p"] == 0.95
        assert responses_body["top_k"] == 20
        assert responses_body["chat_template_kwargs"] == {
            "enable_thinking": True,
            "preserve_thinking": True,
        }
        for unsupported in ("min_p", "presence_penalty", "repetition_penalty"):
            assert unsupported not in responses_body
        assert [request.url for request in upstream.requests] == [
            httpx.URL("http://127.0.0.1:49152/v1/chat/completions"),
            httpx.URL("http://127.0.0.1:49152/v1/responses"),
        ]

    def test_stopped_missing_and_unavailable_services_return_actionable_errors(
        self,
    ) -> None:
        resolver = FakeResolver(
            [
                GatewayRoute(service="stopped", state="stopped"),
                GatewayRoute(
                    service="broken",
                    state="unavailable",
                    endpoint="http://127.0.0.1:49153",
                ),
            ]
        )
        upstream = FakeUpstreamClient()
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            stopped = client.post(
                "/v1/responses", json={"model": "stopped", "input": "x"}
            )
            missing = client.post(
                "/v1/responses", json={"model": "missing", "input": "x"}
            )
            broken = client.post(
                "/v1/responses", json={"model": "broken", "input": "x"}
            )

        assert (stopped.status_code, stopped.json()["error"]["code"]) == (
            409,
            "service_stopped",
        )
        assert "mlxctl service start stopped" in stopped.json()["error"]["action"]
        assert (missing.status_code, missing.json()["error"]["code"]) == (
            404,
            "service_not_found",
        )
        assert "mlxctl service list" in missing.json()["error"]["action"]
        assert (broken.status_code, broken.json()["error"]["code"]) == (
            503,
            "service_unavailable",
        )
        assert "mlxctl service inspect broken" in broken.json()["error"]["action"]
        assert upstream.requests == []

    def test_resolver_cannot_route_to_an_arbitrary_destination(self) -> None:
        resolver = FakeResolver(
            [_ready_route("https://example.com:443", service="unsafe")]
        )
        upstream = FakeUpstreamClient()
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            response = client.post(
                "/v1/responses", json={"model": "unsafe", "input": "x"}
            )

        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_upstream_endpoint"
        assert upstream.requests == []

    def test_streaming_response_is_forwarded_and_upstream_is_closed(self) -> None:
        resolver = FakeResolver([_ready_route("http://[::1]:49152")])
        stream = ChunkStream([b"data: one\n\n", b"data: two\n\n", b"data: [DONE]\n\n"])
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "x-request-id": "upstream-1",
                },
                stream=stream,
            )
        )
        activity = FakeActivity()
        app = create_gateway(
            resolver, client_factory=lambda: upstream, activity=activity
        )

        with (
            TestClient(app) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "coding", "stream": True, "messages": []},
            ) as response,
        ):
            body = b"".join(response.iter_bytes())

        assert body == b"data: one\n\ndata: two\n\ndata: [DONE]\n\n"
        assert response.headers["content-type"] == "text/event-stream"
        assert response.headers["x-request-id"] == "upstream-1"
        assert stream.pulled == 3
        assert stream.closed
        assert activity.events == [("begin", "coding"), ("end", "coding")]
        assert activity.active["coding"] == 0

    def test_responses_stream_stops_and_releases_activity_at_terminal_event(self):
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        terminal = (
            b": keepalive\n\n"
            b"event: response.completed\n"
            b'data: {"type":"response.completed","response":{"id":"resp-1"}}\n\n'
        )
        stream = PostTerminalStream([terminal[:37], terminal[37:]])
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
            )
        )
        activity = FakeActivity()
        app = create_gateway(
            resolver, client_factory=lambda: upstream, activity=activity
        )

        with (
            TestClient(app) as client,
            client.stream(
                "POST",
                "/v1/responses",
                json={"model": "coding", "stream": True, "input": "hello"},
            ) as response,
        ):
            body = b"".join(response.iter_bytes())

        assert body == terminal
        assert stream.closed
        assert activity.events == [("begin", "coding"), ("end", "coding")]
        assert activity.active["coding"] == 0

    def test_stream_close_failure_still_releases_activity(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        stream = ChunkStream([b"data: [DONE]\n\n"])
        upstream = FakeUpstreamClient()
        upstream_response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

        async def fail_close() -> None:
            raise RuntimeError("upstream close failed")

        upstream_response.aclose = fail_close
        upstream.responses.append(upstream_response)
        activity = FakeActivity()
        app = create_gateway(
            resolver, client_factory=lambda: upstream, activity=activity
        )

        with (
            pytest.raises(RuntimeError, match="upstream close failed"),
            TestClient(app) as client,
        ):
            client.post(
                "/v1/chat/completions",
                json={"model": "coding", "stream": True, "messages": []},
            )

        assert activity.events == [("begin", "coding"), ("end", "coding")]
        assert activity.active["coding"] == 0

    def test_invalid_json_or_model_is_rejected_without_contacting_upstream(
        self,
    ) -> None:
        resolver = FakeResolver([])
        upstream = FakeUpstreamClient()
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            invalid_json = client.post(
                "/v1/responses",
                content=b"{",
                headers={"content-type": "application/json"},
            )
            missing_model = client.post("/v1/responses", json={"input": "x"})

        assert invalid_json.status_code == 400
        assert invalid_json.json()["error"]["code"] == "invalid_json"
        assert missing_model.status_code == 400
        assert missing_model.json()["error"]["code"] == "model_required"
        assert upstream.requests == []

    def test_oversized_request_is_rejected_before_buffering_or_routing(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        app = create_gateway(
            resolver,
            client_factory=lambda: upstream,
            max_request_bytes=64,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={"model": "coding", "input": "x" * 128},
            )

        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        assert upstream.requests == []

    def test_proxy_requires_json_and_rejects_non_loopback_browser_origins(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            wrong_type = client.post(
                "/v1/responses",
                content='{"model":"coding"}',
                headers={"content-type": "text/plain"},
            )
            hostile_origin = client.post(
                "/v1/responses",
                json={"model": "coding", "input": "x"},
                headers={"origin": "https://attacker.example"},
            )

        assert wrong_type.status_code == 415
        assert wrong_type.json()["error"]["code"] == "unsupported_media_type"
        assert hostile_origin.status_code == 403
        assert hostile_origin.json()["error"]["code"] == "origin_not_allowed"
        assert upstream.requests == []

    def test_bounded_admission_rejects_excess_work_before_upstream(self) -> None:
        class RejectingActivity(FakeActivity):
            def begin(self, service: str) -> bool:
                self.events.append(("rejected", service))
                return False

        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        upstream = FakeUpstreamClient()
        activity = RejectingActivity()
        app = create_gateway(
            resolver, client_factory=lambda: upstream, activity=activity
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/responses", json={"model": "coding", "input": "x"}
            )

        assert response.status_code == 429
        assert response.json()["error"]["code"] == "service_busy"
        assert upstream.requests == []


@pytest.mark.asyncio(loop_scope="function")
class TestGatewayStreaming:
    async def test_downstream_backpressure_and_disconnect_close_upstream(self) -> None:
        resolver = FakeResolver([_ready_route("http://127.0.0.1:49152")])
        stream = ChunkStream([b"data: one\n\n", b"data: two\n\n", b"data: three\n\n"])
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
            )
        )
        app = create_gateway(resolver, client_factory=lambda: upstream)
        first_chunk_waiting = asyncio.Event()
        release_first_chunk = asyncio.Event()
        body_messages = 0

        request_body = json.dumps(
            {"model": "coding", "stream": True, "messages": []}
        ).encode()
        received_request = False

        async def receive():
            nonlocal received_request
            if not received_request:
                received_request = True
                return {
                    "type": "http.request",
                    "body": request_body,
                    "more_body": False,
                }
            return await asyncio.Future()

        async def send(message):
            nonlocal body_messages
            if message["type"] != "http.response.body" or not message.get("body"):
                return
            body_messages += 1
            if body_messages == 1:
                first_chunk_waiting.set()
                await release_first_chunk.wait()
                return
            raise OSError("client disconnected")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 60000),
            "server": ("127.0.0.1", 8766),
            "root_path": "",
            "state": {"http_client": upstream},
        }

        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(first_chunk_waiting.wait(), timeout=1)
        await asyncio.sleep(0)
        assert stream.pulled == 1, "upstream must not outrun downstream send"

        release_first_chunk.set()
        outcome = await asyncio.gather(task, return_exceptions=True)
        assert isinstance(outcome[0], Exception)
        assert stream.pulled == 2
        assert stream.closed


class SingleModelServer(ThreadingHTTPServer):
    """A runtime server that loads whatever a request names, as mlx_lm does.

    A request for anything but the launched model drops the loaded model and
    then fails, so the next correct request has to load it again.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _SingleModelHandler)
        self.loaded: tuple[object, ...] | None = (LAUNCHED_MODEL, None, "default")
        self.loads = 0
        self.bodies: list[dict[str, object]] = []
        self.request_targets: list[str] = []
        self.release = threading.Event()
        self.release.set()
        self.released_in_time = True

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def load(self, body: dict[str, object]) -> bool:
        requested = (
            body.get("model"),
            body.get("adapters", body.get("adapter_path")),
            body.get("draft_model", "default"),
        )
        if requested != self.loaded:
            self.loaded = None
            if requested != (LAUNCHED_MODEL, None, "default"):
                return False
            self.loaded = requested
            self.loads += 1
        return True


class _SingleModelHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, SingleModelServer)
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        server.bodies.append(body)
        server.request_targets.append(self.path)
        if not server.load(body):
            self._start(404, "application/json")
            self.wfile.write(b'{"error": "model not found"}')
            return
        model = body["model"]
        responses = self.path == "/v1/responses"
        if not body.get("stream"):
            self._start(200, "application/json")
            kind = "response" if responses else "chat.completion"
            self.wfile.write(json.dumps({"object": kind, "model": model}).encode())
            return
        self._start(200, "text/event-stream")
        if responses:
            events = [
                _event({"type": kind, **extra}, name=kind)
                for kind, extra in (
                    ("response.created", {"response": {"model": model}}),
                    ("response.output_text.delta", {"delta": f"model {model}"}),
                    ("response.completed", {"response": {"model": model}}),
                )
            ]
        else:
            events = [
                b": keepalive 1/2\n\n",
                _event({"model": model, "choices": [{"delta": {"content": "é"}}]}),
                _event({"model": model, "choices": [], "usage": {"total_tokens": 2}}),
                b"data: [DONE]\n\n",
            ]
        for index, event in enumerate(events):
            if index == len(events) - 1:
                server.released_in_time = server.release.wait(5)
            # Split each event inside its text and inside its separator.
            for part in (event[:25], event[25:-1], event[-1:]):
                self.wfile.write(part)
                self.wfile.flush()

    def _start(self, status: int, content_type: str) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.end_headers()


def _event(payload: dict[str, object], *, name: str | None = None) -> bytes:
    prefix = f"event: {name}\n" if name else ""
    return f"{prefix}data: {json.dumps(payload)}\n\n".encode()


def _payloads(body: bytes) -> list[dict[str, object]]:
    return [
        json.loads(line.removeprefix(b"data: "))
        for line in body.splitlines()
        if line.startswith(b"data: {")
    ]


class TestGatewayLaunchedModel:
    @pytest.fixture
    def server(self) -> Iterator[SingleModelServer]:
        with SingleModelServer() as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                yield server
            finally:
                server.release.set()
                server.shutdown()
                thread.join()

    @pytest.fixture
    def client(self, server: SingleModelServer) -> Iterator[httpx.Client]:
        """A client of a real loopback Gateway in front of the server."""

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        gateway = GatewayRuntime(host="127.0.0.1", port=port)
        gateway.set_route(
            "coding", "ready", server.endpoint, launched_model=LAUNCHED_MODEL
        )
        gateway.start()
        try:
            with httpx.Client(
                base_url=gateway.endpoint, trust_env=False, timeout=10
            ) as client:
                yield client
        finally:
            gateway.stop(10)

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    def test_requests_keep_the_launched_model_loaded(
        self, server: SingleModelServer, client: httpx.Client, path: str
    ) -> None:
        for _attempt in range(2):
            response = client.post(path, json={"model": "coding"})

            assert response.status_code == 200
            assert response.json()["model"] == "coding"
            assert LAUNCHED_MODEL not in response.text
        assert server.loads == 0

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    def test_the_query_string_is_not_forwarded(
        self, server: SingleModelServer, client: httpx.Client, path: str
    ) -> None:
        response = client.post(f"{path}?extra=value", json={"model": "coding"})

        assert response.status_code == 200
        assert server.request_targets == [path]

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    def test_streamed_events_name_the_service_as_they_arrive(
        self, server: SingleModelServer, client: httpx.Client, path: str
    ) -> None:
        server.release.clear()
        received = b""
        with client.stream(
            "POST", path, json={"model": "coding", "stream": True}
        ) as response:
            for chunk in response.iter_raw():
                received += chunk
                # The server holds its last event until the earlier ones arrive.
                if received.count(b"\n\n") >= 2:
                    server.release.set()

        assert server.released_in_time
        payloads = _payloads(received)
        if path == "/v1/responses":
            # Generated text is the model's own output and stays as it was.
            assert payloads == [
                {"type": "response.created", "response": {"model": "coding"}},
                {
                    "type": "response.output_text.delta",
                    "delta": f"model {LAUNCHED_MODEL}",
                },
                {"type": "response.completed", "response": {"model": "coding"}},
            ]
            assert received.startswith(b"event: response.created\ndata: ")
        else:
            assert payloads == [
                {"model": "coding", "choices": [{"delta": {"content": "é"}}]},
                {"model": "coding", "choices": [], "usage": {"total_tokens": 2}},
            ]
            assert received.startswith(b": keepalive 1/2\n\n")
            assert received.endswith(b"data: [DONE]\n\n")
        assert server.loads == 0

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
    @pytest.mark.parametrize(
        "field", ["adapters", "adapter", "adapter_path", "draft_model"]
    )
    def test_a_request_never_changes_what_a_server_has_loaded(
        self, server: SingleModelServer, client: httpx.Client, field: str, path: str
    ) -> None:
        for value in ("other", "", False):
            refused = client.post(path, json={"model": "coding", field: value})

            assert refused.status_code == 400
            assert refused.json()["error"]["code"] == "load_selector_not_allowed"
            assert refused.json()["error"]["param"] == field
        assert server.bodies == []

        accepted = client.post(path, json={"model": "coding", field: None})

        assert accepted.status_code == 200
        assert server.bodies == [{"model": LAUNCHED_MODEL}]
        assert server.loads == 0

    def test_run_without_a_recorded_launched_model_is_not_sent_requests(self) -> None:
        upstream = FakeUpstreamClient()
        resolver = FakeResolver(
            [GatewayRoute("coding", "ready", "http://127.0.0.1:49152")]
        )
        app = create_gateway(resolver, client_factory=lambda: upstream)

        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"model": "coding"})

        assert response.status_code == 503
        error = response.json()["error"]
        assert error["code"] == "launched_model_unknown"
        assert "mlxctl service stop coding" in error["action"]
        assert upstream.requests == []

    @pytest.mark.parametrize("line_ending", [b"\n", b"\r\n", b"\r"])
    def test_events_split_at_every_byte_name_the_service(
        self, line_ending: bytes
    ) -> None:
        event = json.dumps({"model": LAUNCHED_MODEL}).encode()
        end = line_ending * 2
        # The last event has no separator, as when a server closes early.
        body = b"data: " + event + end + b"id: 1" + line_ending + b"data: " + event
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                stream=ChunkStream([bytes([byte]) for byte in body]),
            )
        )
        app = create_gateway(
            FakeResolver([_ready_route("http://127.0.0.1:49152")]),
            client_factory=lambda: upstream,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions", json={"model": "coding", "stream": True}
            )

        assert _payloads(response.content) == [{"model": "coding"}] * 2
        assert b"id: 1" in response.content

    def test_body_that_is_not_json_passes_through(self) -> None:
        upstream = FakeUpstreamClient()
        upstream.responses.append(
            httpx.Response(
                404,
                headers={"content-type": "application/json"},
                stream=ChunkStream([b"Not ", b"Found"]),
            )
        )
        app = create_gateway(
            FakeResolver([_ready_route("http://127.0.0.1:49152")]),
            client_factory=lambda: upstream,
        )

        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"model": "coding"})

        assert (response.status_code, response.content) == (404, b"Not Found")

    @pytest.mark.parametrize("escape", [True, False])
    @pytest.mark.parametrize(
        ("status", "content_type", "template"),
        [
            (404, "application/json", '{"error": "no MODEL here"}'),
            (500, "application/json", '{"detail": [{"msg": "no MODEL here"}]}'),
            (500, "application/json", "no MODEL here"),
            (200, "application/json", '{"error": "no MODEL here"}'),
            (
                200,
                "application/json",
                '{"status": "failed", "error": null, "reason": "no MODEL here"}',
            ),
            (502, "text/plain", "no MODEL here"),
            (200, "text/event-stream", 'data: {"error": "no MODEL here"}\n\n'),
            (200, "text/event-stream", "event: error\ndata: no MODEL here\n\n"),
            (
                200,
                "text/event-stream",
                (
                    'data: {"type": "response.failed", '
                    '"response": {"error": {"message": "no MODEL here"}}}\n\n'
                ),
            ),
            (503, "text/event-stream", 'data: {"detail": "no MODEL here"}\n\n'),
            (503, "text/event-stream", "no MODEL here"),
        ],
    )
    def test_upstream_errors_name_the_service_instead_of_the_launched_model(
        self, status: int, content_type: str, template: str, escape: bool
    ) -> None:
        # JSON writes this quote and accent differently from plain text.
        model = '/cache/modèle "a"/0123'
        text = json.dumps(model, ensure_ascii=escape)[1:-1]
        if escape:
            text = text.replace("/", "\\/") if "{" in template else text
        body = template.replace("MODEL", text).encode()
        response = self._upstream_reply(status, content_type, body, model=model)

        assert response.status_code == status
        assert "no coding here" in response.text
        assert "0123" not in response.text

    @pytest.mark.parametrize(
        ("status", "content_type", "body"),
        [
            # Only the launched model itself is replaced in an error.
            (404, "application/json", b'{"error":  "no /cache/other here"}'),
            # A reply that already names the service needs no change.
            (200, "application/json", b'{"model":  "coding", "text": "/cache/a"}'),
            # Generated text is not an error.
            (200, "application/json", b'{"error": null, "text": "/cache/a"}'),
            (200, "text/event-stream", b'data: {"error": null, "x": "/cache/a"}\n\n'),
        ],
    )
    def test_other_upstream_text_is_unchanged(
        self, status: int, content_type: str, body: bytes
    ) -> None:
        response = self._upstream_reply(status, content_type, body, model="/cache/a")

        assert (response.status_code, response.content) == (status, body)

    @pytest.mark.parametrize("status", [200, 500])
    @pytest.mark.parametrize(
        "extra",
        ["9" * 5000, "[" * 5000 + "]" * 5000, "[" * 200_000 + "]" * 200_000],
        ids=["long integer", "deep", "very deep"],
    )
    @pytest.mark.parametrize("streamed", [True, False])
    def test_json_python_cannot_handle_arrives_whole(
        self, status: int, extra: str, streamed: bool
    ) -> None:
        body = '{"model": "MODEL", "error": "no MODEL here", "extra": ' + extra + "}"
        content_type = "application/json"
        if streamed:
            body = f"data: {body}\n\n"
            content_type = "text/event-stream"

        response = self._upstream_reply(
            status,
            content_type,
            body.replace("MODEL", "/cache/a").encode(),
            model="/cache/a",
        )

        assert response.status_code == status
        # Newer Python versions can handle the nesting and then drop the spaces.
        received = response.text.replace(" ", "")
        assert received == body.replace("MODEL", "coding").replace(" ", "")

    def _upstream_reply(
        self, status: int, content_type: str, body: bytes, *, model: str
    ) -> httpx.Response:
        """Return what a client receives when the upstream sends this reply."""

        upstream = FakeUpstreamClient()
        # Split the reply inside the model.
        middle = body.index(b"ache")
        upstream.responses.append(
            httpx.Response(
                status,
                headers={"content-type": content_type},
                stream=ChunkStream([body[:middle], body[middle:]]),
            )
        )
        route = GatewayRoute(
            "coding", "ready", "http://127.0.0.1:49152", launched_model=model
        )
        app = create_gateway(FakeResolver([route]), client_factory=lambda: upstream)
        with TestClient(app) as client:
            reply = client.post("/v1/responses", json={"model": "coding"})
        return httpx.Response(reply.status_code, content=reply.content)
