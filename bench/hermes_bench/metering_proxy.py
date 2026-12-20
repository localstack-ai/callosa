from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import CancelledError as FutureCancelledError, wait as wait_futures
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import queue
import threading
from typing import Any

import httpx

from bench.hermes_bench.models import ProxyCallRecord
from callosa.config import CallosaConfig
from callosa.proxy import OpenAICognitiveProxy, derive_upstream_base


class _AsyncLoopThread:
    """Dedicated daemon event loop thread for running async OpenAICognitiveProxy inside ThreadingHTTPServer."""

    def __init__(self) -> None:
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        loop.run_forever()

    def submit_coro(self, coro: Any):
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def run_coro(self, coro: Any, timeout: float = 600.0) -> Any:
        return self.submit_coro(coro).result(timeout=timeout)

    def stop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)


class MeteringProxyServer:
    """Embedded OpenAI-compatible HTTP proxy that meters exact token, KV cache, and Callosa stats per task."""

    def __init__(
        self,
        *,
        config: CallosaConfig,
        arm: int,
        upstream_endpoint: str,
        mounted_brains: list[str] | None = None,
        db_paths: list[str] | None = None,
        traces_dir: str | pathlib.Path = "traces",
        metrics_jsonl_path: str | pathlib.Path | None = None,
        api_key: str = "local",
        max_completion_tokens: int | None = None,
    ) -> None:
        self.config = config.model_copy(deep=True)
        self.arm = arm
        self.upstream_base_url = derive_upstream_base(upstream_endpoint)
        self.mounted_brains = list(mounted_brains) if mounted_brains is not None else []
        self.db_paths = db_paths
        self.traces_dir = pathlib.Path(traces_dir)
        self.metrics_jsonl_path = pathlib.Path(metrics_jsonl_path) if metrics_jsonl_path else None
        self.api_key = api_key
        self.max_completion_tokens = int(max_completion_tokens) if max_completion_tokens and max_completion_tokens > 0 else None

        self._lock = threading.Lock()
        self._active_task_id = "unassigned"
        self._records_by_task: dict[str, list[ProxyCallRecord]] = {}
        self._active_futures: set[Any] = set()
        self._loop_thread: _AsyncLoopThread | None = None
        self._server: ThreadingHTTPServer | None = None
        self._serve_thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def set_active_task(self, task_id: str) -> None:
        with self._lock:
            self._active_task_id = task_id

    def get_active_task(self) -> str:
        with self._lock:
            return self._active_task_id

    def _register_future(self, fut: Any) -> None:
        with self._lock:
            self._active_futures.add(fut)

        def _discard(done_fut: Any) -> None:
            with self._lock:
                self._active_futures.discard(done_fut)

        fut.add_done_callback(_discard)

    def cancel_in_flight(self, wait_s: float = 3.0) -> int:
        """Cancel any still-running upstream requests so GPU slots are released immediately."""
        with self._lock:
            pending = [f for f in self._active_futures if not f.done()]
        for fut in pending:
            fut.cancel()
        if pending and wait_s > 0:
            wait_futures(pending, timeout=wait_s)
        return len(pending)

    def collect_task_metrics(self, task_id: str) -> list[ProxyCallRecord]:
        with self._lock:
            return list(self._records_by_task.get(task_id, []))

    def _on_proxy_event(self, evt: dict[str, Any], *, task_id: str | None = None) -> None:
        if evt.get("type") != "proxy_request_complete":
            return
        with self._lock:
            resolved_task_id = task_id if task_id is not None else self._active_task_id
            rec = ProxyCallRecord(
                request_id=str(evt.get("request_id") or ""),
                task_id=resolved_task_id,
                arm=int(evt.get("arm", self.arm)),
                wall_clock_ms=float(evt.get("wall_clock_ms") or 0.0),
                prompt_tokens=int(evt.get("prompt_tokens") or 0),
                cached_tokens=int(evt.get("cached_tokens") or 0),
                uncached_prompt_tokens=int(evt.get("uncached_prompt_tokens") or 0),
                completion_tokens=int(evt.get("completion_tokens") or 0),
                reasoning_tokens=int(evt.get("reasoning_tokens") or 0),
                total_tokens=int(evt.get("total_tokens") or 0),
                cache_hit_rate=float(evt.get("cache_hit_rate") or 0.0),
                upstream_segments=int(evt.get("upstream_segments") or 1),
                scans=int(evt.get("scans") or 0),
                intuitions=int(evt.get("intuitions") or 0),
                conscious_calls=int(evt.get("conscious_calls") or 0),
                prefix_resumes=int(evt.get("prefix_resumes") or 0),
                bounded_fallbacks=int(evt.get("bounded_fallbacks") or 0),
                tool_calls_count=int(evt.get("tool_calls_count") or 0),
                finish_reason=str(evt.get("finish_reason") or "stop"),
            )
            self._records_by_task.setdefault(resolved_task_id, []).append(rec)
            if self.metrics_jsonl_path is not None:
                self.metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.metrics_jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(rec.model_dump_json() + "\n")

    def start(self) -> "MeteringProxyServer":
        if self._server is not None:
            return self
        self._loop_thread = _AsyncLoopThread()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") in {"/v1/models", "/models"}:
                    try:
                        headers = {}
                        if outer.api_key:
                            headers["Authorization"] = f"Bearer {outer.api_key}"
                        r = httpx.get(f"{outer.upstream_base_url}/models", headers=headers, timeout=15.0)
                        self.send_response(r.status_code)
                        self.send_header("Content-Type", r.headers.get("content-type", "application/json"))
                        self.send_header("Content-Length", str(len(r.content)))
                        self.end_headers()
                        self.wfile.write(r.content)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                    return
                if self.path.startswith("/health"):
                    self._send_json(HTTPStatus.OK, {"ok": True, "arm": outer.arm})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return

                clean_path = self.path.split("?", 1)[0].rstrip("/")
                if clean_path not in {"/v1/chat/completions", "/chat/completions"}:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unsupported endpoint: {self.path}"})
                    return

                auth_header = self.headers.get("Authorization", "")
                req_task_id = outer.get_active_task()
                if outer.max_completion_tokens is not None and isinstance(body, dict):
                    cap = outer.max_completion_tokens
                    cur_max = body.get("max_tokens")
                    cur_comp = body.get("max_completion_tokens")
                    if cur_max is None or (isinstance(cur_max, int) and cur_max > cap):
                        body["max_tokens"] = cap
                    if isinstance(cur_comp, int) and cur_comp > cap:
                        body["max_completion_tokens"] = cap

                proxy = OpenAICognitiveProxy(
                    config=outer.config,
                    mounted_brains=outer.mounted_brains,
                    arm=outer.arm,
                    upstream_base_url=outer.upstream_base_url,
                    api_key=outer.api_key,
                    db_paths=outer.db_paths,
                    traces_dir=outer.traces_dir,
                    on_event=lambda evt, _tid=req_task_id: outer._on_proxy_event(evt, task_id=_tid),
                    self_port=outer.port,
                )

                assert outer._loop_thread is not None
                if not body.get("stream", False):
                    fut = outer._loop_thread.submit_coro(
                        proxy.complete_chat_non_streaming(body, profile="bench", auth_header=auth_header)
                    )
                    outer._register_future(fut)
                    try:
                        res = fut.result(timeout=600.0)
                        self._send_json(HTTPStatus.OK, res)
                    except (BrokenPipeError, ConnectionResetError, OSError, FutureCancelledError):
                        if not fut.done():
                            fut.cancel()
                    except Exception as exc:
                        if not fut.done():
                            fut.cancel()
                        self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                    return

                chunk_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

                async def _produce() -> None:
                    stream = proxy.stream_chat_completion(body, profile="bench", auth_header=auth_header)
                    try:
                        async for ch in stream:
                            chunk_q.put({"kind": "chunk", "data": ch})
                    except Exception as exc:
                        chunk_q.put({"kind": "error", "message": str(exc)})
                    finally:
                        with contextlib.suppress(BaseException):
                            await stream.aclose()
                        chunk_q.put(None)

                fut = outer._loop_thread.submit_coro(_produce())
                outer._register_future(fut)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                try:
                    while True:
                        try:
                            item = chunk_q.get(timeout=15.0)
                        except queue.Empty:
                            try:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                            except OSError:
                                break
                            if fut.done():
                                break
                            continue
                        if item is None:
                            try:
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                            break
                        if item.get("kind") == "error":
                            err_payload = json.dumps({"error": {"message": item["message"]}})
                            try:
                                self.wfile.write(f"data: {err_payload}\n\n".encode("utf-8"))
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                            break
                        try:
                            line = f"data: {json.dumps(item['data'])}\n\n".encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                        except OSError:
                            break
                finally:
                    if not fut.done():
                        fut.cancel()
                        try:
                            fut.result(timeout=2.0)
                        except (FutureCancelledError, TimeoutError, Exception):
                            pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._serve_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._serve_thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._serve_thread is not None:
            self._serve_thread.join(timeout=2.0)
            self._serve_thread = None
        if self._loop_thread is not None:
            self._loop_thread.stop()
            self._loop_thread = None

    def __enter__(self) -> "MeteringProxyServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
