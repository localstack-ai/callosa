from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import threading
import time
from typing import Any

import httpx
import pytest
import yaml

from callosa.config import CallosaConfig
from callosa.gui_server import create_demo_brain, create_gui_server
from callosa.hermes_bridge import list_hermes_profiles, set_hermes_profile_route


class _FakeUpstreamState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.completions_requests: list[dict[str, Any]] = []
        self.reject_prefix: bool = False


def _start_fake_upstream():
    state = _FakeUpstreamState()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models"):
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": "qwen4-test-model", "object": "model", "owned_by": "test"}],
                    }
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path.startswith("/v1/completions"):
                state.completions_requests.append(req)
                prompt = str(req.get("prompt") or "")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def emit_cmpl(text: str, finish_reason: str | None = None) -> None:
                    obj = {
                        "id": "cmpl-1",
                        "object": "text_completion",
                        "created": 1,
                        "model": "qwen4-test-model",
                        "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}],
                    }
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if '<intuition id="412"' in prompt:
                    emit_cmpl("Reconciled #412 via KV.\n</think>\nExpand/contract KV answer.")
                    emit_cmpl("", finish_reason="stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                emit_cmpl("<think>\nFirst let us inspect the users migration goal. ")
                time.sleep(0.02)
                emit_cmpl("Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production.")
                time.sleep(0.02)
                emit_cmpl("\n</think>\nNaive KV", finish_reason="stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            state.requests.append(req)
            msgs = req.get("messages") or []
            sys_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
            non_sys_msgs = [m for m in msgs if m.get("role") != "system"]
            non_sys_txt = " ".join(
                f"{m.get('content') or ''} {m.get('reasoning_content') or ''}" for m in non_sys_msgs
            )

            # Simulate strict cloud API rejecting prefix:true or cache_prompt
            if state.reject_prefix and (
                req.get("cache_prompt") or any(m.get("prefix") for m in msgs)
            ):
                err = json.dumps({"error": "prefix/cache_prompt not supported"}).encode("utf-8")
                self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            # Case 1: Tool-calling test (includes '/>' inside tool arguments)
            if "TOOL_JSX_TEST" in non_sys_txt:
                emit({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"reasoning_content": "Preparing HTML tool payload."}, "finish_reason": None}]})
                emit({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_jsx_1", "type": "function", "function": {"name": "write_ui", "arguments": ""}}]}, "finish_reason": None}]})
                emit({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"html":"<div class=\\"card\\"/><span/>"}'}}]}, "finish_reason": None}]})
                emit({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Case 2: Mid-thought <intuition> continuation
            if '<intuition id="412"' in non_sys_txt:
                # If upstream received prefix:true with reasoning_content, echo prefix like Radiance does!
                prefix_msg = next((m for m in reversed(msgs) if m.get("prefix") and m.get("reasoning_content")), None)
                if prefix_msg:
                    echoed = str(prefix_msg["reasoning_content"])
                    emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"reasoning_content": echoed + "Reconciled #412: switching to expand/contract."}, "finish_reason": None}]})
                else:
                    emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"reasoning_content": "Reconciled #412: switching to expand/contract."}, "finish_reason": None}]})
                emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"content": "Safe expand/contract plan applied (SOUL intact)."}, "finish_reason": None}]})
                emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Initial segment
            assert "HERMES_SOUL_MARKER" in sys_txt
            tokens = [
                "First let us inspect the users migration goal. ",
                "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production.",
            ]
            for t in tokens:
                emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"reasoning_content": t}, "finish_reason": None}]})
                time.sleep(0.02)
            emit({"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "qwen4-test-model", "choices": [{"index": 0, "delta": {"content": "Naive fallback"}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state


@pytest.fixture()
def proxy_env(tmp_path: pathlib.Path):
    upstream_srv, upstream_state = _start_fake_upstream()
    upstream_port = upstream_srv.server_address[1]

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    default_src = pathlib.Path(__file__).resolve().parent.parent / "configs" / "default.toml"
    (cfg_dir / "default.toml").write_text(default_src.read_text(encoding="utf-8"), encoding="utf-8")

    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "# Hermes main config\nmodel:\n  default: qwen4-test-model\n  base_url: http://127.0.0.1:8000/v1\nmemory:\n  provider: locira\n",
        encoding="utf-8",
    )
    coder_dir = hermes_home / "profiles" / "coder"
    coder_dir.mkdir(parents=True)
    (coder_dir / "config.yaml").write_text(
        "model:\n  default: qwen4-test-model\n  base_url: http://127.0.0.1:8000/v1\n",
        encoding="utf-8",
    )

    gui_srv = create_gui_server(
        host="127.0.0.1",
        port=0,
        default_config="configs/default.toml",
        workspace_root=tmp_path,
        hermes_home=hermes_home,
        auto_discover_proxy=False,
    )
    gui_port = gui_srv.server_address[1]
    t = threading.Thread(target=gui_srv.serve_forever, daemon=True)
    t.start()

    base_url = f"http://127.0.0.1:{gui_port}"
    cfg = CallosaConfig().model_dump()
    cfg["transport"]["mode"] = "universal_api"
    cfg["transport"]["submode"] = "b1"
    cfg["transport"]["endpoint"] = f"http://127.0.0.1:{upstream_port}/v1/chat/completions"
    cfg["transport"]["model"] = "qwen4-test-model"
    cfg["locira"]["backend"] = "sqlite"
    cfg["locira"]["project_db_path"] = str(db_path)

    r_state = httpx.post(
        f"{base_url}/api/proxy/state",
        json={
            "arm": 3,
            "mounted_brains": ["permanent", "project"],
            "config": cfg,
            "profile_brains": {"coder": ["project"]},
        },
        timeout=3.0,
    )
    assert r_state.status_code == 200

    try:
        yield base_url, upstream_state, hermes_home, gui_port, cfg
    finally:
        gui_srv.shutdown()
        gui_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()


def test_proxy_default_upfront_off_prefix_echo_stripped_and_hidden_xml(proxy_env) -> None:
    base_url, upstream_state, _, _, cfg = proxy_env

    # 1. /v1/models and /p/coder/v1/models
    r_m1 = httpx.get(f"{base_url}/v1/models", timeout=3.0)
    assert r_m1.status_code == 200
    assert r_m1.json()["data"][0]["id"] == "qwen4-test-model"
    assert httpx.get(f"{base_url}/p/coder/v1/models", timeout=3.0).status_code == 200

    # 2. Default proxy config: enable_upfront_in_proxy=False, hide_injected_xml_downstream=True, continuation_mode=auto
    chunks: list[dict[str, Any]] = []
    with httpx.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": True,
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER: You are Hermes."},
                {"role": "user", "content": "Migrate the users table with zero downtime."},
            ],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunks.append(json.loads(raw))

    reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
    content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))

    # Verify prefix echo was NOT duplicated and <intuition> XML was hidden from downstream agent
    assert reasoning.count("First let us inspect") == 1
    assert "<intuition" not in reasoning
    assert "Reconciled #412: switching to expand/contract." in reasoning
    assert "Safe expand/contract plan applied" in content

    # Verify upstream got NO <upfront_memory_brief> (since enable_upfront_in_proxy=False)
    assert "<upfront_memory_brief>" not in upstream_state.requests[0]["messages"][0]["content"]
    # Verify continuation used native prefix:true + reasoning_content + cache_prompt:true
    assert len(upstream_state.requests) == 2
    cont_msg = upstream_state.requests[1]["messages"][-1]
    assert cont_msg.get("prefix") is True
    assert '<intuition id="412"' in cont_msg.get("reasoning_content", "")
    assert upstream_state.requests[1].get("cache_prompt") is True


def test_proxy_upfront_switch_on_and_visible_xml(proxy_env) -> None:
    base_url, upstream_state, _, _, cfg = proxy_env

    cfg_on = json.loads(json.dumps(cfg))
    cfg_on["proxy"]["enable_upfront_in_proxy"] = True
    cfg_on["proxy"]["hide_injected_xml_downstream"] = False
    httpx.post(f"{base_url}/api/proxy/state", json={"config": cfg_on}, timeout=3.0).raise_for_status()

    chunks: list[dict[str, Any]] = []
    with httpx.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": True,
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER: You are Hermes."},
                {"role": "user", "content": "Migrate the users table with zero downtime."},
            ],
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunks.append(json.loads(raw))

    reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
    assert "<upfront_memory_brief>" in upstream_state.requests[0]["messages"][0]["content"]
    assert '<intuition id="412"' in reasoning


def test_proxy_auto_fallback_to_bounded_on_cloud_400(proxy_env) -> None:
    base_url, upstream_state, _, _, _ = proxy_env
    upstream_state.reject_prefix = True

    r = httpx.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": False,
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER"},
                {"role": "user", "content": "Migrate the users table with zero downtime."},
            ],
        },
        timeout=10.0,
    )
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert "Safe expand/contract plan applied" in msg["content"]
    # Confirm fallback stripped prefix:true and cache_prompt on retry
    assert any(not any(m.get("prefix") for m in rq["messages"]) and not rq.get("cache_prompt") for rq in upstream_state.requests)


def test_proxy_text_completions_mode_a_interception(proxy_env) -> None:
    base_url, upstream_state, _, _, _ = proxy_env

    r = httpx.post(
        f"{base_url}/v1/completions",
        json={
            "model": "qwen4-test-model",
            "prompt": "<|im_start|>user\nMigrate the users table.<|im_end|>\n<|im_start|>assistant\n",
            "stream": False,
        },
        timeout=10.0,
    )
    assert r.status_code == 200
    text = r.json()["choices"][0]["text"]
    assert "Expand/contract KV answer." in text
    assert len(upstream_state.completions_requests) == 2
    assert '<intuition id="412"' in upstream_state.completions_requests[1]["prompt"]


def test_proxy_preserves_tool_calls_with_self_closing_tags(proxy_env) -> None:
    base_url, _, _, _, _ = proxy_env

    r = httpx.post(
        f"{base_url}/p/coder/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": False,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "write_ui", "parameters": {"type": "object", "properties": {"html": {"type": "string"}}}},
                }
            ],
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER"},
                {"role": "user", "content": "TOOL_JSX_TEST render card"},
            ],
        },
        timeout=10.0,
    )
    assert r.status_code == 200
    data = r.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tc = choice["message"]["tool_calls"][0]
    assert tc["id"] == "call_jsx_1"
    assert tc["function"]["name"] == "write_ui"
    assert json.loads(tc["function"]["arguments"])["html"] == '<div class="card"/><span/>'


def test_hermes_bridge_surgical_routing_and_restore(proxy_env) -> None:
    base_url, _, hermes_home, gui_port, _ = proxy_env

    profiles = list_hermes_profiles(hermes_home=hermes_home, callosa_base=base_url)
    assert {p["name"] for p in profiles} == {"default", "coder"}
    assert all(not p["routed_via_callosa"] for p in profiles)

    r_route = httpx.post(
        f"{base_url}/api/hermes/route",
        json={"profile_name": "default", "enable_callosa": True},
        timeout=3.0,
    )
    assert r_route.status_code == 200
    default_cfg_text = (hermes_home / "config.yaml").read_text(encoding="utf-8")
    assert "# Hermes main config" in default_cfg_text
    assert f":{gui_port}/v1" in default_cfg_text
    assert (hermes_home / "config.yaml.callosa.bak").is_file()
    parsed = yaml.safe_load(default_cfg_text)
    assert parsed["memory"]["provider"] == "locira"

    r_restore = httpx.post(
        f"{base_url}/api/hermes/route",
        json={"profile_name": "default", "enable_callosa": False},
        timeout=3.0,
    )
    assert r_restore.status_code == 200
    restored_parsed = yaml.safe_load((hermes_home / "config.yaml").read_text(encoding="utf-8"))
    assert restored_parsed["model"]["base_url"] == "http://127.0.0.1:8000/v1"

    res = set_hermes_profile_route("coder", True, callosa_base=base_url, hermes_home=hermes_home)
    assert res["base_url"] == f"{base_url}/p/coder/v1"


def test_hermes_bridge_named_custom_provider_routing_and_restore(proxy_env) -> None:
    base_url, _, hermes_home, _, _ = proxy_env
    named_dir = hermes_home / "profiles" / "named_coder"
    named_dir.mkdir(parents=True, exist_ok=True)
    named_cfg = named_dir / "config.yaml"
    named_cfg.write_text(
        "# Named provider profile\n"
        "model:\n"
        "  default: Qwen4\n"
        "  provider: c\n"
        f"  base_url: {base_url}/p/named_coder/v1\n"
        "providers:\n"
        "  c:\n"
        "    name: c\n"
        "    base_url: http://127.0.0.1:8000/v1\n"
        "    models:\n"
        "      Qwen4: {}\n",
        encoding="utf-8",
    )

    profiles = list_hermes_profiles(hermes_home=hermes_home, callosa_base=base_url)
    by_name = {p["name"]: p for p in profiles}
    assert by_name["named_coder"]["routed_via_callosa"] is False
    assert by_name["named_coder"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert by_name["named_coder"]["named_provider"] == "c"

    r_route = httpx.post(
        f"{base_url}/api/hermes/route",
        json={"profile_name": "named_coder", "enable_callosa": True},
        timeout=3.0,
    )
    assert r_route.status_code == 200
    routed_text = named_cfg.read_text(encoding="utf-8")
    assert "# Named provider profile" in routed_text
    routed_parsed = yaml.safe_load(routed_text)
    assert routed_parsed["model"]["base_url"] == f"{base_url}/p/named_coder/v1"
    assert routed_parsed["providers"]["c"]["base_url"] == f"{base_url}/p/named_coder/v1"
    assert routed_parsed["providers"]["c"]["models"] == {"Qwen4": {}}
    routed_profiles = {p["name"]: p for p in r_route.json()["profiles"]}
    assert routed_profiles["named_coder"]["routed_via_callosa"] is True

    r_restore = httpx.post(
        f"{base_url}/api/hermes/route",
        json={"profile_name": "named_coder", "enable_callosa": False},
        timeout=3.0,
    )
    assert r_restore.status_code == 200
    restored_parsed = yaml.safe_load(named_cfg.read_text(encoding="utf-8"))
    assert restored_parsed["model"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert restored_parsed["providers"]["c"]["base_url"] == "http://127.0.0.1:8000/v1"
    restored_profiles = {p["name"]: p for p in r_restore.json()["profiles"]}
    assert restored_profiles["named_coder"]["routed_via_callosa"] is False


def test_hermes_route_heals_stale_8080_upstream(proxy_env) -> None:
    base_url, _, hermes_home, _, orig_cfg = proxy_env
    heal_dir = hermes_home / "profiles" / "heal_coder"
    heal_dir.mkdir(parents=True, exist_ok=True)
    (heal_dir / "config.yaml").write_text(
        "model:\n"
        "  default: Qwen4\n"
        "  provider: c\n"
        "providers:\n"
        "  c:\n"
        "    name: c\n"
        "    base_url: http://127.0.0.1:8000/v1\n",
        encoding="utf-8",
    )

    stale_cfg = yaml.safe_load(yaml.safe_dump(orig_cfg))
    stale_cfg["transport"]["endpoint"] = "http://127.0.0.1:8080/v1/completions"
    stale_cfg["transport"]["mode"] = "local_kv"

    try:
        r_stale = httpx.post(
            f"{base_url}/api/proxy/state",
            json={"config": stale_cfg},
            timeout=3.0,
        )
        assert r_stale.status_code == 200
        assert r_stale.json()["upstream_base"] == "http://127.0.0.1:8080/v1"

        r_route = httpx.post(
            f"{base_url}/api/hermes/route",
            json={"profile_name": "heal_coder", "enable_callosa": True},
            timeout=3.0,
        )
        assert r_route.status_code == 200

        r_ps = httpx.get(f"{base_url}/api/proxy/state", timeout=3.0)
        assert r_ps.status_code == 200
        ps = r_ps.json()
        assert ps["upstream_base"] == "http://127.0.0.1:8000/v1"
        assert ps["config"]["transport"]["endpoint"] == "http://127.0.0.1:8000/v1/chat/completions"
        assert ps["config"]["transport"]["mode"] == "universal_api"
    finally:
        httpx.post(f"{base_url}/api/proxy/state", json={"config": orig_cfg}, timeout=3.0)


def test_telemetry_dashboard_aggregation_and_reset(proxy_env) -> None:
    base_url, _, _, _, cfg = proxy_env

    # Reset telemetry cleanly first
    r_reset = httpx.post(f"{base_url}/api/telemetry/reset", json={}, timeout=3.0)
    assert r_reset.status_code == 200
    assert r_reset.json()["kpis"]["total_requests"] == 0

    # 1. Run a proxied request (Hermes / OpenAI client)
    r_proxy = httpx.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": False,
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER"},
                {"role": "user", "content": "Migrate the users table with zero downtime."},
            ],
        },
        timeout=10.0,
    )
    assert r_proxy.status_code == 200

    # 2. Run a Studio chat stream (mock mode)
    studio_cfg = json.loads(json.dumps(cfg))
    studio_cfg["transport"]["mode"] = "mock"
    with httpx.stream(
        "POST",
        f"{base_url}/api/run/stream",
        json={
            "prompt": "Migrate the users table with zero downtime.",
            "arm": 3,
            "mounted_brains": ["permanent", "project"],
            "config": studio_cfg,
            "session_id": "tel_studio",
            "reset_session": True,
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for _ in resp.iter_lines():
            pass

    r_tel = httpx.get(f"{base_url}/api/telemetry", timeout=3.0)
    assert r_tel.status_code == 200
    snap = r_tel.json()
    k = snap["kpis"]
    assert k["total_requests"] == 2
    assert k["proxy_requests"] == 1
    assert k["studio_requests"] == 1
    assert k["active_requests"] == 0
    assert k["total_scans"] >= 2
    assert k["total_intuitions"] >= 2
    assert k["prefix_resumes"] >= 1
    assert snap["lobe_counts"]["amygdala"] >= 2
    assert snap["brain_hits"].get("project", 0) >= 2
    assert len(snap["recent_ratios"]) >= 2
    assert len(snap["recent_events"]) >= 2

    # Reset clears all counters back to 0
    r_reset2 = httpx.post(f"{base_url}/api/telemetry/reset", json={}, timeout=3.0)
    assert r_reset2.status_code == 200
    assert r_reset2.json()["kpis"]["total_requests"] == 0
    assert r_reset2.json()["kpis"]["total_scans"] == 0


def test_telemetry_hydrates_from_traces(tmp_path: pathlib.Path) -> None:
    from callosa.gui_server import TelemetryCollector

    tdir = tmp_path / "traces"
    tdir.mkdir()
    sample = tdir / "proxy_3_abc123.jsonl"
    sample.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "subconscious_scan",
                        "request_id": "proxy_3_abc123",
                        "profile": "default",
                        "clause_index": 1,
                        "clause": "Dropping legacy_token directly",
                        "latency_ms": 142.5,
                        "decision": "fired",
                        "top_ratio": 1.24,
                        "top_id": 412,
                        "top_title": "Never drop legacy_token",
                        "top_region": "amygdala",
                        "top_brain": "permanent",
                    }
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    collector = TelemetryCollector()
    collector.hydrate_from_traces(tdir)
    snap = collector.snapshot()
    assert snap["kpis"]["total_requests"] == 1
    assert snap["kpis"]["proxy_requests"] == 1
    assert snap["kpis"]["total_scans"] == 1
    assert snap["kpis"]["total_intuitions"] == 1
    assert snap["lobe_counts"]["amygdala"] == 1
    assert snap["brain_hits"]["permanent"] == 1


def test_proxy_zero_mounted_brains_is_pure_passthrough(proxy_env) -> None:
    base_url, upstream_state, _, _, _ = proxy_env

    # Clear all mounted brains (0 brains mounted)
    r_state = httpx.post(f"{base_url}/api/proxy/state", json={"mounted_brains": []}, timeout=3.0)
    assert r_state.status_code == 200
    assert r_state.json()["mounted_brains"] == []

    r_reset = httpx.post(f"{base_url}/api/telemetry/reset", json={}, timeout=3.0)
    assert r_reset.status_code == 200

    upstream_state.requests.clear()
    r = httpx.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": "qwen4-test-model",
            "stream": False,
            "messages": [
                {"role": "system", "content": "HERMES_SOUL_MARKER: You are Hermes."},
                {"role": "user", "content": "Migrate the users table with zero downtime."},
            ],
        },
        timeout=10.0,
    )
    assert r.status_code == 200
    assert len(upstream_state.requests) == 1
    # Upstream received the untouched system message with NO <callosa_cognitive_layer>
    assert upstream_state.requests[0]["messages"][0]["content"] == "HERMES_SOUL_MARKER: You are Hermes."
    tel = httpx.get(f"{base_url}/api/telemetry", timeout=3.0).json()
    assert tel["kpis"]["total_scans"] == 0
    assert tel["kpis"]["total_intuitions"] == 0


def test_trainer_proxy_endpoints_and_ui_present(proxy_env) -> None:
    base_url, _, _, _, orig_cfg = proxy_env
    captured: list[tuple[str, str, dict]] = []

    class _MockLociraTrainerHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _reply(self, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/v1/trainer/status"):
                captured.append(("GET", self.path, {}))
                self._reply(
                    {
                        "ok": True,
                        "available": True,
                        "topics": [{"slug": "food", "name": "Food"}],
                        "trainers": [{"slug": "food", "running": False, "cycle": 3}],
                        "defaults": {"model": "Qwen4-35B-A3B-Unbound", "endpoint": "http://127.0.0.1:8000/v1"},
                    }
                )
            elif self.path.startswith("/v1/trainer/log"):
                captured.append(("GET", self.path, {}))
                self._reply({"ok": True, "running": False, "log": "cycle 3 done"})
            else:
                self._reply({"ok": True})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            captured.append(("POST", self.path, body))
            if self.path.startswith("/v1/trainer/start"):
                self._reply({"ok": True, "slug": body.get("topic") or "rocket", "output": "started"})
            elif self.path.startswith("/v1/trainer/stop"):
                self._reply({"ok": True, "output": "stopped"})
            elif self.path.startswith("/v1/curiosity/seed"):
                self._reply({"id": 77, "uid": "u77", "store": "project"})
            else:
                self._reply({"ok": True})

    locira_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLociraTrainerHandler)
    locira_port = locira_srv.server_address[1]
    t = threading.Thread(target=locira_srv.serve_forever, daemon=True)
    t.start()

    patched_cfg = yaml.safe_load(yaml.safe_dump(orig_cfg))
    patched_cfg["locira"]["server_url"] = f"http://127.0.0.1:{locira_port}"

    try:
        r_cfg = httpx.post(f"{base_url}/api/proxy/state", json={"config": patched_cfg}, timeout=3.0)
        assert r_cfg.status_code == 200

        html = httpx.get(f"{base_url}/", timeout=3.0).text
        assert 'id="trainerView"' in html
        assert 'class="trainer-scroll"' in html
        assert 'id="trNewName"' in html
        assert 'id="trNewGoal"' in html
        assert 'id="trNewSeeds"' in html

        r_st = httpx.get(f"{base_url}/api/trainer/status", timeout=3.0)
        assert r_st.status_code == 200
        assert r_st.json()["trainers"][0]["slug"] == "food"

        r_start = httpx.post(
            f"{base_url}/api/trainer/start",
            json={"topic": "__question__", "question": "How do pintle injectors work?", "seeds": ["Seed A"], "plan_only": True},
            timeout=3.0,
        )
        assert r_start.status_code == 200
        assert r_start.json()["ok"] is True

        r_seed = httpx.post(
            f"{base_url}/api/trainer/seed",
            json={"brain": "trainer:food", "question": "What triggers Maillard browning?"},
            timeout=3.0,
        )
        assert r_seed.status_code == 200
        assert r_seed.json()["id"] == 77

        r_stop = httpx.post(f"{base_url}/api/trainer/stop", json={"topic": "food"}, timeout=3.0)
        assert r_stop.status_code == 200
        assert r_stop.json()["ok"] is True

        start_calls = [c for c in captured if c[1].startswith("/v1/trainer/start")]
        assert start_calls and start_calls[0][2]["seeds"] == ["Seed A"]
        assert start_calls[0][2]["plan_only"] is True
        seed_calls = [c for c in captured if c[1].startswith("/v1/curiosity/seed")]
        assert seed_calls and "brain=trainer:food" in seed_calls[0][1]
        assert seed_calls[0][2]["question"] == "What triggers Maillard browning?"
    finally:
        httpx.post(f"{base_url}/api/proxy/state", json={"config": orig_cfg}, timeout=3.0)
        locira_srv.shutdown()
        locira_srv.server_close()

