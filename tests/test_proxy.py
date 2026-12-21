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
    cfg["proxy"]["injection_style"] = "xml"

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


def test_proxy_usage_metering_and_kv_prefix_stability(tmp_path: pathlib.Path) -> None:
    """Verify Arm 0 & Arm 3 capture Radiance timings+usage without double-counting and keep system prompt KV-stable."""
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy
    from callosa.gui_server import create_demo_brain

    seen_requests: list[dict[str, Any]] = []

    class _MeterHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append(req)
            msgs = req.get("messages") or []
            non_sys = " ".join(f"{m.get('content') or ''} {m.get('reasoning_content') or ''}" for m in msgs if m.get("role") != "system")

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if "ARM0_TEST" in non_sys:
                emit({"id": "m0", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}, "finish_reason": None}]})
                emit({"id": "m0", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"cmd":"ls"}'}}]}, "finish_reason": None}]})
                emit({"id": "m0", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]})
                # Radiance emits timings on finish_reason chunk AND usage+timings on final chunk; must NOT double-count!
                emit({
                    "id": "m0", "object": "chat.completion.chunk", "created": 1, "model": "qwen",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "timings": {"prompt_n": 100, "cache_n": 80, "predicted_n": 10},
                })
                emit({
                    "id": "m0", "object": "chat.completion.chunk", "created": 1, "model": "qwen",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 10,
                        "total_tokens": 110,
                        "prompt_tokens_details": {"cached_tokens": 80},
                        "completion_tokens_details": {"reasoning_tokens": 4},
                    },
                    "timings": {"prompt_n": 100, "cache_n": 80, "predicted_n": 10},
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if '<intuition id="412"' in non_sys:
                emit({"id": "m3", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Safe expand/contract"}, "finish_reason": "stop"}]})
                emit({
                    "id": "m3", "object": "chat.completion.chunk", "created": 1, "model": "qwen",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 20,
                        "total_tokens": 220,
                        "prompt_tokens_details": {"cached_tokens": 150},
                        "completion_tokens_details": {"reasoning_tokens": 8},
                    },
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            emit({"id": "m3", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": "First let us inspect the users migration goal. "}, "finish_reason": None}]})
            emit({"id": "m3", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production."}, "finish_reason": None}]})
            emit({"id": "m3", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Naive"}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MeterHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    db_file = tmp_path / "demo.db"
    create_demo_brain(str(db_file))
    cfg = CallosaConfig()
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.transport.mode = "universal_api"
    cfg.transport.endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    cfg.proxy.injection_style = "xml"

    events: list[dict[str, Any]] = []

    async def _run() -> None:
        p0 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=[],
            arm=0,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            traces_dir=tmp_path / "traces",
            on_event=lambda e: events.append(e),
        )
        async for _ in p0.stream_chat_completion(
            {"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "ARM0_TEST"}]}
        ):
            pass

        p3 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_file)],
            traces_dir=tmp_path / "traces",
            on_event=lambda e: events.append(e),
        )
        async for _ in p3.stream_chat_completion(
            {
                "model": "qwen",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": "Migrate the users table with zero downtime."},
                ],
            }
        ):
            pass
        async for _ in p3.stream_chat_completion(
            {
                "model": "qwen",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": "Migrate the users table with zero downtime."},
                    {"role": "assistant", "content": "Checking..."},
                    {"role": "user", "content": "Wrap up now with final verification for legacy_token!"},
                ],
            }
        ):
            pass

    try:
        asyncio.run(_run())
        completes = [e for e in events if e.get("type") == "proxy_request_complete"]
        assert len(completes) == 3

        c0 = completes[0]
        assert c0["prompt_tokens"] == 100
        assert c0["cached_tokens"] == 80
        assert c0["uncached_prompt_tokens"] == 20
        assert c0["completion_tokens"] == 10
        assert c0["reasoning_tokens"] == 4
        assert c0["total_tokens"] == 110
        assert c0["cache_hit_rate"] == 80.0
        assert c0["tool_calls_count"] == 1
        assert seen_requests[0]["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "ARM0_TEST"}]

        c3_first = completes[1]
        assert c3_first["prompt_tokens"] == 200
        assert c3_first["cached_tokens"] == 150
        assert c3_first["cache_hit_rate"] == 75.0
        assert c3_first["upstream_segments"] == 2
        assert c3_first["completion_tokens"] >= 20

        # System message in turn 1 and turn 2 of Arm 3 must stay byte-for-byte identical for KV cache!
        turn1_sys = seen_requests[1]["messages"][0]["content"]
        turn2_sys = seen_requests[-1]["messages"][0]["content"]
        assert turn1_sys == turn2_sys

        # Cross-turn dedup: #412 fired on turn 1, must NOT re-fire on turn 2 of same session!
        assert c3_first["intuitions"] == 1
        assert completes[2]["intuitions"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_cross_turn_verb_dedup_and_session_reset(tmp_path: pathlib.Path) -> None:
    """Verify repeated identical <brain/> verbs dedup across turns while new Turn-1 sessions reset cleanly."""
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy, reset_session_dedup_cache
    from callosa.gui_server import create_demo_brain

    reset_session_dedup_cache()
    seen_conts: list[str] = []

    class _VerbHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            prefix_msg = next((m for m in reversed(msgs) if m.get("prefix") and m.get("reasoning_content")), None)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if prefix_msg:
                seen_conts.append(str(prefix_msg["reasoning_content"]))
                emit({"id": "v1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Done"}, "finish_reason": "stop"}]})
            else:
                emit({"id": "v1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": '<brain op="walk" id="412" />'}, "finish_reason": None}]})
                emit({"id": "v1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Fallback"}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _VerbHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    db_file = tmp_path / "demo.db"
    create_demo_brain(str(db_file))
    cfg = CallosaConfig()
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.transport.mode = "universal_api"
    cfg.transport.endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    cfg.proxy.injection_style = "xml"

    async def _run() -> None:
        p3 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_file)],
            traces_dir=tmp_path / "traces",
        )
        # Turn 1: walk id=412 executes normally
        async for _ in p3.stream_chat_completion({"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}]}):
            pass
        # Turn 2 same session: identical walk id=412 must dedup
        async for _ in p3.stream_chat_completion({"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}]}):
            pass
        # Fresh Turn 1 with same S1/U1: must reset and execute normally again
        async for _ in p3.stream_chat_completion({"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}]}):
            pass

    try:
        asyncio.run(_run())
        assert len(seen_conts) == 3
        assert '<mem op="walk"' in seen_conts[0]
        assert not seen_conts[0].endswith("\n")
        assert '<mem op="dedup">' in seen_conts[1]
        assert not seen_conts[1].endswith("\n")
        assert '<mem op="walk"' in seen_conts[2]
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_mid_sentence_cues_and_no_repeated_dedup_loop_in_single_turn(tmp_path: pathlib.Path) -> None:
    """Mid-sentence continuation cues prevent newline XML cloning and repeat deduped <brain/> tags do not loop."""
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy, reset_session_dedup_cache
    from callosa.gui_server import create_demo_brain

    reset_session_dedup_cache()
    seen_conts: list[str] = []

    class _LoopHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            prefix_msg = next((m for m in reversed(msgs) if m.get("prefix") and m.get("reasoning_content")), None)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if prefix_msg:
                seen_conts.append(str(prefix_msg["reasoning_content"]))
                if any(str(m.get("content") or "") == "U2" for m in msgs):
                    # Turn 2: re-emit the exact same <brain/> again after dedup; must NOT cause a 3rd segment!
                    emit({"id": "l1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": '<brain op="walk" id="412" /> ok '}, "finish_reason": None}]})
                emit({"id": "l1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Finished"}, "finish_reason": "stop"}]})
            else:
                emit({"id": "l1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": 'Check <brain op="walk" id="412" />'}, "finish_reason": None}]})
                emit({"id": "l1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Init"}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    db_file = tmp_path / "demo.db"
    create_demo_brain(str(db_file))
    cfg = CallosaConfig()
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.transport.mode = "universal_api"
    cfg.transport.endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    cfg.proxy.injection_style = "xml"

    async def _run() -> None:
        p3 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_file)],
            traces_dir=tmp_path / "traces",
        )
        # Turn 1 establishes walk 412
        async for _ in p3.stream_chat_completion({"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}]}):
            pass
        # Turn 2 emits walk 412 on seg 0 (dedup fires once) AND again on seg 1 (ignored, no 2nd dedup segment)
        async for _ in p3.stream_chat_completion({"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}]}):
            pass

    try:
        asyncio.run(_run())
        # Seg 1 of Turn 1 + Seg 1 of Turn 2 (Turn 2 seg 1 re-emit did NOT trigger another prefix segment)
        assert len(seen_conts) == 2
        assert seen_conts[0].endswith("Using the memory lookup above, ")
        assert seen_conts[1].endswith("Skipping that duplicate lookup and continuing my analysis: ")
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_inner_voice_and_bracket_walk_end_to_end(tmp_path: pathlib.Path) -> None:
    """Default inner_voice mode injects zero XML, echoes first-person recollections, intercepts [walk #id], and dedups."""
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy, reset_session_dedup_cache
    from callosa.gui_server import create_demo_brain

    reset_session_dedup_cache()
    seen_conts: list[str] = []
    seen_sys: list[str] = []

    class _InnerVoiceHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            seen_sys.append(str(msgs[0].get("content") or ""))
            prefix_msg = next((m for m in reversed(msgs) if m.get("prefix") and m.get("reasoning_content")), None)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if prefix_msg is None:
                emit(
                    {
                        "id": "iv1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "qwen",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "reasoning_content": (
                                        "Let us plan to migrate the users table by dropping legacy_token immediately during deployment."
                                    )
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            else:
                pr = str(prefix_msg["reasoning_content"])
                seen_conts.append(pr)
                if len(seen_conts) == 1:
                    # Emit [walk #412] mid-thought after subconscious intuition fired
                    emit(
                        {
                            "id": "iv1",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "qwen",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": "yes, relevant. [walk #412]"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elif len(seen_conts) == 2:
                    # Repeat [walk #412] -> must hit dedup once
                    emit(
                        {
                            "id": "iv1",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "qwen",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": "double check [walk #412]"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                else:
                    # Third continuation: repeat again -> must NOT loop; finish cleanly
                    emit(
                        {
                            "id": "iv1",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "qwen",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": "ignoring [walk #412] now. "},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    emit(
                        {
                            "id": "iv1",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "qwen",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "Using expand/contract migration."},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _InnerVoiceHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    db_file = tmp_path / "demo.db"
    create_demo_brain(str(db_file))
    cfg = CallosaConfig()
    assert cfg.proxy.injection_style == "inner_voice"
    assert cfg.proxy.echo_inner_voice_downstream is False
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.gate.max_subconscious_interrupts = 1
    cfg.verbs.max_conscious_calls = 3
    cfg.transport.mode = "universal_api"
    cfg.transport.endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"

    reasoning_parts: list[str] = []
    content_parts: list[str] = []

    async def _run() -> None:
        p3 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_file)],
            traces_dir=tmp_path / "traces",
        )
        async for ch in p3.stream_chat_completion(
            {
                "model": "qwen",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "HERMES"},
                    {"role": "user", "content": "Migrate the users table with zero downtime."},
                ],
            }
        ):
            choices = ch.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning_parts.append(str(d["reasoning_content"]))
                if d.get("content"):
                    content_parts.append(str(d["content"]))

    try:
        asyncio.run(_run())
        full_r = "".join(reasoning_parts)
        full_c = "".join(content_parts)
        assert "<intuition" not in seen_sys[0]
        assert "[walk #ID]" in seen_sys[0]
        # Seg 1: subconscious intuition fired as first-person inner voice with ZERO XML
        assert len(seen_conts) == 3
        assert "(#412):" in seen_conts[0]
        assert "<intuition" not in seen_conts[0]
        assert "<mem" not in seen_conts[0]
        assert "(#412):" not in full_r
        # Seg 2: [walk #412] returned full #412 AND linked neighbor (#413 or #415)
        assert "(Recalling from memory — walk from #412" in seen_conts[1]
        assert "#412 [" in seen_conts[1]
        assert any(nid in seen_conts[1] for nid in ("#413 [", "#415 [", "#414 ["))
        assert "<mem" not in seen_conts[1]
        # Seg 3: duplicate [walk #412] deduped cleanly once and stopped looping
        assert "(I already pulled that memory earlier — skipping duplicate lookup.)" in seen_conts[2]
        assert "Using expand/contract migration." in full_c
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_async_background_scan_does_not_block_stream(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    """Slow subconscious scans run concurrently with streamed tokens instead of stalling every clause."""
    import asyncio
    from callosa.gui_server import create_demo_brain
    from callosa.monitor import SubconsciousMonitor
    from callosa.proxy import OpenAICognitiveProxy, reset_session_dedup_cache

    reset_session_dedup_cache()
    scan_calls = 0
    orig_scan = SubconsciousMonitor.scan_clause

    async def _slow_scan(self, clause, wm):
        nonlocal scan_calls
        scan_calls += 1
        await asyncio.sleep(0.15)
        return await orig_scan(self, clause, wm)

    monkeypatch.setattr(SubconsciousMonitor, "scan_clause", _slow_scan)

    class _MultiClauseHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            has_prefix = any(m.get("prefix") for m in msgs)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if has_prefix:
                emit({"id": "bg1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "Done safely."}, "finish_reason": "stop"}]})
            else:
                for i in range(6):
                    emit({"id": "bg1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"reasoning_content": f"Step {i} checking normal application behavior and reviewing the routine schema plan carefully. "}, "finish_reason": None}]})
                    time.sleep(0.01)
                emit({"id": "bg1", "object": "chat.completion.chunk", "created": 1, "model": "qwen", "choices": [{"index": 0, "delta": {"content": "All done."}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MultiClauseHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    db_file = tmp_path / "demo.db"
    create_demo_brain(str(db_file))
    cfg = CallosaConfig()
    cfg.locira.backend = "sqlite"
    cfg.locira.enable_telemetry = False
    cfg.monitor.min_clause_tokens = 8
    cfg.gate.thresholds["tau_amyg"] = 99.0
    cfg.gate.thresholds["tau_neocortex"] = 99.0
    cfg.transport.mode = "universal_api"
    cfg.transport.endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"

    async def _run() -> float:
        p3 = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_file)],
            traces_dir=tmp_path / "traces",
        )
        t0 = time.perf_counter()
        async for _ in p3.stream_chat_completion(
            {"model": "qwen", "stream": True, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Check schema"}]}
        ):
            pass
        return time.perf_counter() - t0

    try:
        elapsed = asyncio.run(_run())
        assert scan_calls >= 1
        # 6 clauses at 150ms each synchronously would be >= 0.90s; non-blocking + 1-slot coalescing finishes fast.
        assert elapsed < 0.55, f"Expected non-blocking scan <0.55s, got {elapsed:.3f}s (calls={scan_calls})"
    finally:
        srv.shutdown()
        srv.server_close()


def test_varied_inner_voice_leads_and_zero_boilerplate_cue() -> None:
    from callosa.models import MemoryItem
    from callosa.prompts import build_system_prompt, get_inner_voice_header
    from callosa.proxy import _detect_newly_completed_verb, _strip_injected_memory_blocks
    from callosa.verbs import format_intuition_inner_voice, format_mem_inner_voice

    leads = set()
    for iid in range(13360, 13366):
        item = MemoryItem(
            id=iid,
            brain="permanent",
            region="amygdala",
            title="Verify recovered round keys",
            content="Always test against independent known plaintext-ciphertext pairs before accepting a key candidate.",
            trust_score=0.95,
            stage="graduated",
        )
        thought, cue = format_intuition_inner_voice(item, max_tokens=150, has_links=True)
        assert cue == ""
        assert "\n" not in thought
        assert f"(related notes: [walk #{iid}])." in thought
        stripped = _strip_injected_memory_blocks(thought)
        assert "[walk #" not in stripped
        assert _detect_newly_completed_verb(thought, f"#{iid}]).") is None
        leads.add(thought.split(f"(#{iid}):", 1)[0])

    assert len(leads) == 6
    sys_prompt = build_system_prompt(3, injection_style="inner_voice", inner_voice_prompt_mode="standard")
    assert get_inner_voice_header("standard") in sys_prompt
    assert "Wait — I remember" not in sys_prompt

    dedup_blk, dedup_cue = format_mem_inner_voice("dedup", [], note="dedup")
    assert "skipping duplicate" in dedup_blk and dedup_cue == ""


def test_walk_inner_voice_uncaps_full_root_memory() -> None:
    from callosa.models import MemoryItem
    from callosa.verbs import format_mem_inner_voice

    long_tail = "FINAL_UNTRUNCATED_SENTINEL_991827"
    root = MemoryItem(
        id=412,
        brain="permanent",
        region="amygdala",
        title="Long runbook root",
        content=("Detail sentence describing exact verification invariants. " * 55) + long_tail,
    )
    assert len(root.content) > 3000
    neighbor = MemoryItem(
        id=415,
        brain="permanent",
        region="neocortex",
        title="Paired playbook",
        content=("Step to execute cleanly and verify output. " * 16) + "NEIGHBOR_TAIL_OK",
    )
    mem_blk, mem_cue = format_mem_inner_voice("walk", [root, neighbor], note="walk from #412 (2 hops)", max_tokens=600)
    assert mem_cue == ""
    assert long_tail in mem_blk
    assert "NEIGHBOR_TAIL_OK" in mem_blk


def test_detect_newly_completed_verb_no_400_char_window_clipping() -> None:
    from callosa.proxy import _detect_newly_completed_verb

    historical = (
        "Wait — I remember a note (#13362): summary... "
        "(truncated; full note & linked memories via [walk #13363]). Now let me check. "
    )
    filler = "Checking round key differential propagation across all S-boxes and masks carefully. " * 8
    assert len(filler) > 450

    assert _detect_newly_completed_verb(historical + filler + "with attack(encrypt_fn", "encrypt_fn") is None
    assert _detect_newly_completed_verb(historical + filler + "arr[0]", "]") is None


def test_detect_newly_completed_verb_ignores_unclosed_backtick_and_triggers_genuine_walk() -> None:
    from callosa.proxy import _detect_newly_completed_verb

    assert _detect_newly_completed_verb("Never write syntax `[walk #1361]", "]") is None
    assert _detect_newly_completed_verb("Never write syntax `[walk #1361]`", "`") is None
    assert _detect_newly_completed_verb("Look at ```\n[walk #1361]", "]") is None
    assert _detect_newly_completed_verb("Let me check [walk #412]", "#412]") == "[walk #412]"
    assert _detect_newly_completed_verb('Searching now [recall "cython numpy headers"]', '"]') == '[recall "cython numpy headers"]'


def test_code_context_tracker_fences_heredocs_and_non_triggers() -> None:
    from callosa.monitor import CodeContextTracker, is_in_code_context

    tr = CodeContextTracker()
    assert not tr.feed("Analyzing the batching problem carefully.\n")
    assert tr.feed("```python\nx = 1\n")
    assert tr.in_code
    assert tr.feed("for i in range(10):\n    print(i)\n")
    assert not tr.feed("```\nNow back to prose.\n")

    # Partial opening fence on current incomplete line locks immediately
    assert is_in_code_context("Draft:\n```python\nprint('hi")
    # Same-line inline code fence must NOT lock
    assert not is_in_code_context("Mentioning ```inline``` in prose. ")
    # Shell heredoc locks until matching delimiter line
    assert is_in_code_context("Run:\npython3 - <<'PY'\nimport json\nprint(1)\n")
    assert not is_in_code_context("Run:\npython3 - <<'PY'\nimport json\nPY\nDone.\n")
    assert is_in_code_context("cat <<EOF\nhello world\n")
    assert not is_in_code_context("cat <<EOF\nhello world\nEOF\nFinished.\n")
    # C++ stream / bitshifts must NOT lock
    assert not is_in_code_context("Check std::cout << x and mask = 1 << n for overflow.\n")


def test_is_code_like_clause_and_safe_injection_boundary() -> None:
    from callosa.monitor import at_safe_injection_boundary, is_code_like_clause

    py_snippet = (
        "4e} (threshold 2.7e8)\n"
        "print(f'Union of shapes: {\n"
        "    for (S,G), rs in sorted(groups.items()):\n"
        "        bid += 1\n"
    )
    assert is_code_like_clause(py_snippet)
    assert is_code_like_clause("def make_plan(reqs, shape_s):")
    assert not is_code_like_clause(
        "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production."
    )
    assert not is_code_like_clause(
        "I should check align(prompt_len, 64) in cost_model.py."
    )
    assert not is_code_like_clause(
        "- First check the prompt length alignment\n- Then verify the decode cost formula"
    )

    # Safe boundaries: English contractions allowed; mid-word / unclosed delims / code lines rejected
    assert at_safe_injection_boundary("I'll verify the batch sizes and don't skip padding checks.")
    assert at_safe_injection_boundary("Ready to move forward.\n\n")
    assert at_safe_injection_boundary("Moving to next thought line\n", allow_newline_fallback=True)
    assert not at_safe_injection_boundary("Moving to next thought line\n", allow_newline_fallback=False)
    assert not at_safe_injection_boundary("for (S,G), rs in sorted(groups.i")
    assert not at_safe_injection_boundary("print(f'Union of shapes: {")
    assert not at_safe_injection_boundary("Checking `some_unclosed_code.")
    assert not at_safe_injection_boundary("x = foo(bar, baz);")
    assert not at_safe_injection_boundary("Wait (still open paren.")


def test_proxy_skips_mid_code_fence_and_defers_to_prose_boundary(tmp_path: pathlib.Path) -> None:
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy

    events: list[dict[str, Any]] = []
    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))

    class _FenceUpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            seen_prefix = any(m.get("prefix") for m in msgs)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(reasoning: str = "", content: str = "", finish: str | None = None) -> None:
                delta: dict[str, Any] = {}
                if reasoning:
                    delta["reasoning_content"] = reasoning
                if content:
                    delta["content"] = content
                obj = {
                    "id": "cfence",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen4-test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if seen_prefix:
                emit(reasoning="Reconciled cleanly after prose boundary.")
                emit(content="Safe plan.", finish="stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # 1) Trigger terms inside an open fenced code block MUST NOT trigger a scan/intuition.
            emit(
                reasoning=(
                    "Drafting script:\n```sql\n"
                    "ALTER TABLE users DROP COLUMN legacy_token;\n"
                    "ALTER TABLE users DROP COLUMN legacy_token;\n"
                    "```\n"
                )
            )
            time.sleep(0.05)
            # 2) Same trigger terms in natural prose ending on a sentence boundary MUST fire.
            emit(reasoning="Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production.")
            time.sleep(0.15)
            emit(content="Naive fallback", finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FenceUpstreamHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.enable_telemetry = False
        cfg.transport.mode = "openai"
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.gate.thresholds["tau_neocortex"] = 0.25
        cfg.proxy.echo_inner_voice_downstream = False
        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project", "permanent"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_path)],
            traces_dir=tmp_path / "traces",
            on_event=events.append,
        )

        async def _run() -> None:
            chunks = []
            async for ch in proxy.stream_chat_completion(
                {
                    "model": "qwen4-test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Help migrate users legacy_token safely."}],
                },
                profile="test",
            ):
                chunks.append(ch)
            assert chunks

        asyncio.run(_run())
        scans = [e for e in events if e.get("type") == "subconscious_scan"]
        assert scans, "Expected prose clause after code fence to be scanned"
        assert all("```sql" not in (s.get("clause") or "") for s in scans)
        assert all(";" not in (s.get("clause") or "") for s in scans)
        completes = [e for e in events if e.get("type") == "proxy_request_complete"]
        assert len(completes) == 1
        assert completes[0]["intuitions"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_aborted_stream_flushes_partial_metrics(tmp_path: pathlib.Path) -> None:
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy

    events: list[dict[str, Any]] = []
    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))

    class _LongStreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for i in range(6):
                obj = {
                    "id": "cabort",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen4-test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "reasoning_content": (
                                    f"Step {i}: I will run ALTER TABLE users DROP COLUMN legacy_token directly in production. "
                                )
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                try:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    break
                time.sleep(0.05)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LongStreamHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.enable_telemetry = False
        cfg.transport.mode = "openai"
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.proxy.echo_inner_voice_downstream = False
        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project", "permanent"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_path)],
            traces_dir=tmp_path / "traces",
            on_event=events.append,
        )

        async def _run_abort() -> None:
            gen = proxy.stream_chat_completion(
                {
                    "model": "qwen4-test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Help migrate users legacy_token safely."}],
                },
                profile="test",
            )
            seen = 0
            try:
                async for _ch in gen:
                    seen += 1
                    if seen >= 2:
                        break
            finally:
                await gen.aclose()

        asyncio.run(_run_abort())
        completes = [e for e in events if e.get("type") == "proxy_request_complete"]
        assert len(completes) == 1
        assert completes[0]["finish_reason"] == "aborted"
        assert completes[0]["aborted"] is True
        assert completes[0]["reasoning_tokens"] > 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_defers_injection_until_sentence_boundary(tmp_path: pathlib.Path) -> None:
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy

    events: list[dict[str, Any]] = []
    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))

    class _MidWordHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            prefix_msg = next((m for m in reversed(msgs) if m.get("prefix") and m.get("reasoning_content")), None)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(reasoning: str = "", content: str = "", finish: str | None = None) -> None:
                delta: dict[str, Any] = {}
                if reasoning:
                    delta["reasoning_content"] = reasoning
                if content:
                    delta["content"] = content
                obj = {
                    "id": "cdefer",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen4-test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if prefix_msg:
                seen_prefixes.append(str(prefix_msg["reasoning_content"]))
                emit(reasoning="Applied #412 safely.")
                emit(content="Done.", finish="stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            emit(reasoning="I will run ALTER TABLE users DROP COLUMN legacy_token directly in production. ")
            emit(reasoning="Now continuing mid-sentence ")
            time.sleep(0.15)
            emit(reasoning="with more unfinished words")
            time.sleep(0.05)
            emit(reasoning=" until sentence ends.")
            time.sleep(0.05)
            emit(content="Fallback.", finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    seen_prefixes: list[str] = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MidWordHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.enable_telemetry = False
        cfg.transport.mode = "openai"
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.gate.thresholds["tau_neocortex"] = 0.25
        cfg.proxy.echo_inner_voice_downstream = False
        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project", "permanent"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_path)],
            traces_dir=tmp_path / "traces",
            on_event=events.append,
        )

        async def _run() -> None:
            async for _ch in proxy.stream_chat_completion(
                {
                    "model": "qwen4-test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Help migrate users legacy_token safely."}],
                },
                profile="test",
            ):
                pass

        asyncio.run(_run())
        assert seen_prefixes, "Expected deferred intuition to fire at sentence boundary"
        before_inject = seen_prefixes[0].split("\n\n", 1)[0]
        assert before_inject.endswith("until sentence ends."), f"Expected injection after sentence end, got: {before_inject[-80:]!r}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_gate_concept_and_content_similarity_dedup_preserves_distinct_domain_notes() -> None:
    from callosa.config import GateConfig
    from callosa.gate import MetacognitiveGate
    from callosa.models import Candidate, MemoryItem
    from callosa.working_memory import WorkingMemory

    gcfg = GateConfig(cooldown_tokens=0, max_subconscious_interrupts=6)
    gcfg.thresholds["tau_amyg"] = 0.72
    gate = MetacognitiveGate(gcfg)
    wm = WorkingMemory.from_prompt("debug file parser and feistel rounds", mounted_brains=["permanent"])

    base_eof = MemoryItem(
        id=3687,
        brain="permanent",
        region="amygdala",
        title="Missing newline at EOF silently drops last assignment",
        content="TRIGGER: Generating config output without appending a trailing newline character. FAILURE: Last line assignment is silently dropped by parser. FIX: Always append a single trailing newline character at EOF.",
        trust_score=0.95,
        stage="graduated",
    )
    dup_4095 = MemoryItem(
        id=4095,
        brain="permanent",
        region="amygdala",
        title="Missing newline at EOF swallows trailing argument",
        content="TRIGGER: Writing script output lacking trailing newline character. FAILURE: Final argument gets swallowed silently. FIX: Append a single trailing newline character at EOF.",
        trust_score=0.95,
        stage="graduated",
    )
    dup_713 = MemoryItem(
        id=713,
        brain="permanent",
        region="amygdala",
        title="Missing trailing newline at end of file",
        content="TRIGGER: Generating config or text output without appending a trailing newline character. FAILURE: Last line assignment is ignored by POSIX parser. FIX: Always append a single trailing newline character.",
        trust_score=0.95,
        stage="graduated",
    )
    dup_5367 = MemoryItem(
        id=5367,
        brain="permanent",
        region="amygdala",
        title="Linecache must append newline to every line",
        content="TRIGGER: Generating config output without appending trailing newline character. FAILURE: Parser silently drops last assignment. FIX: Always append a single trailing newline character at EOF.",
        trust_score=0.95,
        stage="graduated",
    )
    feal_swap = MemoryItem(
        id=13312,
        brain="permanent",
        region="amygdala",
        title="Omitting the final left-right swap after the last Feistel round",
        content="TRIGGER: Implementing the final round of a Feistel cipher. FAILURE: Ciphertext halves are inverted relative to reference decryption. FIX: Swap left and right halves after the final round before merging.",
        trust_score=1.0,
        stage="graduated",
    )
    feal_subkey = MemoryItem(
        id=13314,
        brain="permanent",
        region="amygdala",
        title="Reusing the same subkey for both halves in a Feistel round",
        content="TRIGGER: Key schedule indexing inside round loop. FAILURE: Differential trails collapse because both halves absorb identical key material. FIX: Index distinct round subkeys per round.",
        trust_score=1.0,
        stage="graduated",
    )

    d1 = gate.evaluate([Candidate(item=base_eof, similarity=0.80)], wm, current_token_offset=100)
    assert d1.fire and d1.winner and d1.winner.item.id == 3687

    for dup in (dup_4095, dup_713, dup_5367):
        d_dup = gate.evaluate([Candidate(item=dup, similarity=0.80)], wm, current_token_offset=200)
        assert not d_dup.fire, f"Expected near-duplicate #{dup.id} ({dup.title!r}) to be suppressed"

    df1 = gate.evaluate([Candidate(item=feal_swap, similarity=0.75)], wm, current_token_offset=300)
    assert df1.fire and df1.winner and df1.winner.item.id == 13312
    df2 = gate.evaluate([Candidate(item=feal_subkey, similarity=0.75)], wm, current_token_offset=400)
    assert df2.fire and df2.winner and df2.winner.item.id == 13314


def test_proxy_never_drops_tool_calls_or_resumes_after_length(tmp_path: pathlib.Path) -> None:
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy

    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))

    class _ToolAndLengthHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            user_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(delta: dict[str, Any], finish: str | None = None) -> None:
                obj = {
                    "id": "ctl",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen4-test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            emit({"reasoning_content": "I will run ALTER TABLE users DROP COLUMN legacy_token directly in production. "})
            if "LENGTH_CASE" in user_txt:
                emit({}, finish="length")
            else:
                emit(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "terminal", "arguments": '{"command":"ls"}'},
                            }
                        ]
                    },
                    finish="tool_calls",
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ToolAndLengthHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        events: list[dict[str, Any]] = []
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.enable_telemetry = False
        cfg.transport.mode = "openai"
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.proxy.echo_inner_voice_downstream = False
        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project", "permanent"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_path)],
            traces_dir=tmp_path / "traces",
            on_event=events.append,
        )

        async def _run_case(marker: str) -> list[dict[str, Any]]:
            out = []
            async for ch in proxy.stream_chat_completion(
                {
                    "model": "qwen4-test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": f"{marker}: migrate users legacy_token"}],
                },
                profile="test",
            ):
                out.append(ch)
            return out

        tc_chunks = asyncio.run(_run_case("TOOL_CASE"))
        assert any((c.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") for c in tc_chunks)
        completes = [e for e in events if e.get("type") == "proxy_request_complete"]
        assert completes[-1]["intuitions"] == 0
        assert completes[-1]["prefix_resumes"] == 0

        asyncio.run(_run_case("LENGTH_CASE"))
        completes = [e for e in events if e.get("type") == "proxy_request_complete"]
        assert completes[-1]["finish_reason"] == "length"
        assert completes[-1]["intuitions"] == 0
        assert completes[-1]["prefix_resumes"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_session_dedup_persists_across_compaction_and_length_retry_and_skips_summarizer(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    from callosa.proxy import OpenAICognitiveProxy, reset_session_dedup_cache

    reset_session_dedup_cache()
    db_path = tmp_path / ".locira" / "demo_memory.db"
    create_demo_brain(str(db_path))
    mode_ref = {"finish": "stop"}

    class _CompactionHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            seen_prefix = any(m.get("prefix") for m in msgs)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(reasoning: str = "", content: str = "", finish: str | None = None) -> None:
                delta: dict[str, Any] = {}
                if reasoning:
                    delta["reasoning_content"] = reasoning
                if content:
                    delta["content"] = content
                obj = {
                    "id": "ccmp",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen4-test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if seen_prefix:
                emit(reasoning="Acknowledged.", content="Safe answer.", finish=mode_ref["finish"])
            else:
                emit(reasoning="Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in production.")
                time.sleep(0.15)
                emit(content="Done.", finish=mode_ref["finish"])
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CompactionHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        events: list[dict[str, Any]] = []
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.enable_telemetry = False
        cfg.transport.mode = "openai"
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.gate.thresholds["tau_neocortex"] = 0.25
        cfg.proxy.echo_inner_voice_downstream = False
        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=["project", "permanent"],
            arm=3,
            upstream_base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            db_paths=[str(db_path)],
            traces_dir=tmp_path / "traces",
            on_event=events.append,
        )

        async def _call(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
            body: dict[str, Any] = {"model": "qwen4-test-model", "stream": True, "messages": msgs}
            if tools is not None:
                body["tools"] = tools
            async for _ in proxy.stream_chat_completion(body, profile="test"):
                pass
            return [e for e in events if e.get("type") == "proxy_request_complete"][-1]

        sys_msg = {"role": "system", "content": "STABLE_TASK_SYSTEM_PROMPT"}
        u1 = {"role": "user", "content": "Help migrate users legacy_token safely."}

        # 1) Turn 1 fires #412 and finishes with "stop"
        c1 = asyncio.run(_call([sys_msg, u1]))
        assert c1["intuitions"] >= 1

        # 2) Post-compaction request MUST inherit session dedup and NOT re-fire #412
        compacted = {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary: migrate users legacy_token."}
        c2 = asyncio.run(_call([sys_msg, compacted]))
        assert c2["intuitions"] == 0

        # 3) Compaction summarizer helper (no tools, asks to summarize conversation) MUST skip subconscious scans
        summarizer_sys = {"role": "system", "content": "You produce a concise context compaction summary."}
        c3 = asyncio.run(_call([summarizer_sys, {"role": "user", "content": "Please summarize the conversation history."}], tools=None))
        assert c3["scans"] == 0 and c3["intuitions"] == 0

        # 4) Fresh Turn 1 after normal "stop" resets and fires again; when it ends on "length", immediate retry preserves dedup
        mode_ref["finish"] = "length"
        c4 = asyncio.run(_call([sys_msg, u1]))
        assert c4["intuitions"] >= 1
        mode_ref["finish"] = "stop"
        c5 = asyncio.run(_call([sys_msg, u1]))
        assert c5["intuitions"] == 0

        # 5) Fresh Turn 1 after normal "stop" resets cleanly again
        c6 = asyncio.run(_call([sys_msg, u1]))
        assert c6["intuitions"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_default_toml_loads_promoted_a6_defaults() -> None:
    repo_default = pathlib.Path(__file__).resolve().parent.parent / "configs" / "default.toml"
    cfg = CallosaConfig.load(repo_default)
    assert cfg.monitor.min_clause_tokens == 24
    assert cfg.monitor.max_window_tokens == 40
    assert cfg.gate.cooldown_tokens == 150
    assert cfg.gate.max_subconscious_interrupts == 6
    assert cfg.gate.max_session_interrupts == 0
    assert cfg.gate.whisper_max_tokens == 320
    assert cfg.gate.thresholds["tau_amyg"] == 0.80
    assert cfg.gate.thresholds["tau_neocortex"] == 0.54
    assert cfg.verbs.max_conscious_calls == 4
    assert cfg.verbs.mem_max_tokens == 1200
    assert cfg.proxy.injection_style == "inner_voice"
    assert cfg.proxy.inner_voice_prompt_mode == "standard"
    assert cfg.proxy.echo_inner_voice_downstream is False
    assert cfg.proxy.enable_upfront_in_proxy is False
    assert cfg.proxy.cache_prompt is True


def test_conversational_inner_voice_strips_labels_and_titled_walk_hint_no_self_trigger() -> None:
    from callosa.models import MemoryItem
    from callosa.prompts import get_inner_voice_header
    from callosa.proxy import _detect_newly_completed_verb, _strip_injected_memory_blocks
    from callosa.verbs import format_intuition_inner_voice

    item = MemoryItem(
        id=13152,
        brain="permanent",
        region="amygdala",
        title="Post-receive checkout leaves files owned by git user instead of web server user",
        content=(
            "TRIGGER: A post-receive hook checks out files directly into /var/www. "
            "FAILURE: Nginx returns 403 or stale content due to ownership mismatch. "
            "FIX: Deploy with shared group ownership and chmod g+rX on web root. "
            "VERIFY: Push a test commit and curl the served file."
        ),
        trust_score=1.0,
        stage="graduated",
    )
    thought, cue = format_intuition_inner_voice(
        item,
        max_tokens=320,
        linked_hint=("linked fix", "Deploy with setgid web root"),
        conversational=True,
    )
    assert cue == ""
    assert "(#13152):" not in thought
    for lbl in ("TRIGGER:", "FAILURE:", "FIX:", "VERIFY:"):
        assert lbl not in thought
    assert '(linked fix: "Deploy with setgid web root" — [walk #13152]).' in thought
    stripped = _strip_injected_memory_blocks(thought)
    assert "[walk #" not in stripped
    assert _detect_newly_completed_verb(thought, "#13152]).") is None
    assert "linked fix" in get_inner_voice_header("conversational")



