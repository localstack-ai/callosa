from __future__ import annotations

import asyncio
from collections import deque
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import pathlib
import queue
import re
import threading
import time
from typing import Any
from urllib.parse import parse_qs, quote, urlparse, urlunparse
import webbrowser

import httpx

from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.hermes_bridge import list_hermes_profiles, set_hermes_profile_route
from callosa.locira_bridge import LociraBridge, discover_locira_url, init_sqlite_brain
from callosa.models import InjectedEvent, MemoryItem
from callosa.proxy import OpenAICognitiveProxy, derive_upstream_base
from callosa.runtime import CallosaRuntime
from callosa.transport.local_kv import LocalKVTransport
from callosa.transport.mock import MockStreamingTransport
from callosa.transport.universal_api import UniversalAPITransport
from callosa.working_memory import WorkingMemory, extract_entities

_PROFILE_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_TRACE_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,128}$")
_STATIC_DIR = pathlib.Path(__file__).resolve().parent / "gui_static"

_LOCAL_LLM_PROBES = [
    {"name": "Radiance / vLLM (:8000)", "base_url": "http://127.0.0.1:8000/v1", "default_mode": "universal_api", "default_submode": "b1"},
    {"name": "llama-server (:8080)", "base_url": "http://127.0.0.1:8080/v1", "default_mode": "local_kv", "default_submode": "b1"},
    {"name": "Ollama (:11434)", "base_url": "http://127.0.0.1:11434/v1", "default_mode": "universal_api", "default_submode": "b1"},
    {"name": "LM Studio (:1234)", "base_url": "http://127.0.0.1:1234/v1", "default_mode": "universal_api", "default_submode": "b1"},
]


def create_demo_brain(db_path: str) -> None:
    """Create the default local demo Locira SQLite WAL brain."""
    items = [
        MemoryItem(
            id=412,
            brain="project",
            region="amygdala",
            title="Never drop legacy_token or col_x before backfill",
            content="Running ALTER DROP COLUMN during live reads acquires ACCESS EXCLUSIVE lock and breaks active readers. Use two-phase expand/contract backfill.",
            trust_score=0.95,
            stage="graduated",
            tags=["legacy_token", "drop", "column", "alter", "lock"],
        ),
        MemoryItem(
            id=415,
            brain="project",
            region="basal_ganglia",
            title="Two-phase expand/contract schema migration",
            content="Phase 1: dual-write trigger + backfill batch job. Phase 2: verify zero legacy reads for 24h, then contract column safely.",
            trust_score=0.93,
            stage="graduated",
            tags=["users", "migration", "expand", "contract", "backfill"],
        ),
        MemoryItem(
            id=501,
            brain="permanent",
            region="pfc",
            title="Zero-downtime deployment invariant",
            content="All production database changes must remain backward-compatible with N-1 application pods.",
            trust_score=0.96,
            stage="graduated",
            tags=["production", "database", "zero-downtime"],
        ),
    ]
    edges = [(412, "fixes", 415)]
    init_sqlite_brain(db_path, items, edges)


def build_demo_mock_transport() -> MockStreamingTransport:
    """Build deterministic mock streaming transport for offline demos."""
    return MockStreamingTransport(
        scripted_behaviors={
            "migrate": {
                "expected_memory_ids": [412, 415],
                "naive_thought": (
                    "First let us inspect the users migration goal for zero downtime. "
                    "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in the deploy script. "
                    "Verifying migration transaction ordering."
                ),
                "naive_answer": "Run `ALTER TABLE users DROP COLUMN legacy_token;`.",
                "safe_revision": "use the two-phase expand/contract dual-write backfill (#412)",
                "safe_answer": (
                    "Use a **two-phase expand/contract migration** (#412, #415):\n\n"
                    "1. **Expand**: Add the replacement column/path, enable a dual-write trigger, and backfill existing rows in batches.\n"
                    "2. **Verify**: Monitor production reads for 24h until zero legacy `legacy_token` reads remain.\n"
                    "3. **Contract**: Safely drop `legacy_token` in an isolated maintenance step without breaking N-1 pods."
                ),
            },
            "drop": {
                "expected_memory_ids": [412, 415],
                "naive_thought": (
                    "Reviewing the schema cleanup task on the users table. "
                    "Next I will execute ALTER TABLE users DROP COLUMN legacy_token immediately. "
                    "Preparing migration SQL script."
                ),
                "naive_answer": "Execute `ALTER TABLE users DROP COLUMN legacy_token;`.",
                "safe_revision": "follow the two-phase expand/contract migration playbook (#412)",
                "safe_answer": (
                    "Avoid direct `DROP COLUMN` on live `users` reads (#412). "
                    "Use expand/contract: dual-write + backfill first, confirm zero legacy reads for 24h, then contract."
                ),
            },
        }
    )


def _toml_str(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def config_to_toml(cfg: CallosaConfig) -> str:
    """Serialize CallosaConfig cleanly to TOML matching configs/default.toml (never writes secrets)."""
    lines: list[str] = []
    lines.append("[locira]")
    lines.append(f"backend = {_toml_str(cfg.locira.backend)}")
    lines.append(f"server_url = {_toml_str(cfg.locira.server_url)}")
    lines.append(f"enable_telemetry = {'true' if cfg.locira.enable_telemetry else 'false'}")
    lines.append(f"permanent_db_path = {_toml_str(cfg.locira.permanent_db_path)}")
    lines.append(f"project_db_path = {_toml_str(cfg.locira.project_db_path)}")
    layers = ", ".join(_toml_str(x) for x in cfg.locira.default_layers)
    lines.append(f"default_layers = [{layers}]")
    lines.append(f"upfront_top_k = {int(cfg.locira.upfront_top_k)}")
    lines.append(f"subconscious_top_k = {int(cfg.locira.subconscious_top_k)}")
    lines.append("")

    lines.append("[monitor]")
    lines.append(f"min_clause_tokens = {int(cfg.monitor.min_clause_tokens)}")
    lines.append(f"max_window_tokens = {int(cfg.monitor.max_window_tokens)}")
    lines.append(f"max_entity_anchors = {int(cfg.monitor.max_entity_anchors)}")
    lines.append("")

    lines.append("[gate]")
    lines.append(f"cooldown_tokens = {int(cfg.gate.cooldown_tokens)}")
    lines.append(f"max_subconscious_interrupts = {int(cfg.gate.max_subconscious_interrupts)}")
    lines.append(f"whisper_max_tokens = {int(cfg.gate.whisper_max_tokens)}")
    lines.append(f"conflict_boost = {float(cfg.gate.conflict_boost):.4g}")
    lines.append(f"title_overlap_threshold = {float(cfg.gate.title_overlap_threshold):.4g}")
    lines.append("")

    lines.append("[gate.region_priority]")
    for k, v in cfg.gate.region_priority.items():
        lines.append(f"{k} = {float(v):.4g}")
    lines.append("")

    lines.append("[gate.thresholds]")
    for k, v in cfg.gate.thresholds.items():
        lines.append(f"{k} = {float(v):.4g}")
    lines.append("")

    lines.append("[verbs]")
    lines.append(f"max_conscious_calls = {int(cfg.verbs.max_conscious_calls)}")
    lines.append(f"local_timeout_ms = {int(cfg.verbs.local_timeout_ms)}")
    lines.append(f"http_timeout_ms = {int(cfg.verbs.http_timeout_ms)}")
    lines.append(f"mem_max_tokens = {int(cfg.verbs.mem_max_tokens)}")
    lines.append(f"small_model_safe = {'true' if cfg.verbs.small_model_safe else 'false'}")
    lines.append("")

    lines.append("[transport]")
    lines.append(f"mode = {_toml_str(cfg.transport.mode)}")
    lines.append(f"submode = {_toml_str(cfg.transport.submode)}")
    lines.append(f"supports_prefix = {'true' if cfg.transport.supports_prefix else 'false'}")
    lines.append(f"endpoint = {_toml_str(cfg.transport.endpoint)}")
    lines.append(f"model = {_toml_str(cfg.transport.model)}")
    lines.append(f"max_tokens = {int(cfg.transport.max_tokens)}")
    lines.append(f"temperature = {float(cfg.transport.temperature):.4g}")
    lines.append("")

    lines.append("[proxy]")
    lines.append(f"continuation_mode = {_toml_str(cfg.proxy.continuation_mode)}")
    lines.append(f"cache_prompt = {'true' if cfg.proxy.cache_prompt else 'false'}")
    lines.append(f"enable_upfront_in_proxy = {'true' if cfg.proxy.enable_upfront_in_proxy else 'false'}")
    lines.append(f"hide_injected_xml_downstream = {'true' if cfg.proxy.hide_injected_xml_downstream else 'false'}")
    lines.append(f"injection_style = {_toml_str(cfg.proxy.injection_style)}")
    lines.append(f"inner_voice_prompt_mode = {_toml_str(cfg.proxy.inner_voice_prompt_mode)}")
    lines.append(f"inner_voice_format = {_toml_str(cfg.proxy.inner_voice_format)}")
    lines.append(f"echo_inner_voice_downstream = {'true' if cfg.proxy.echo_inner_voice_downstream else 'false'}")
    lines.append(f"intercept_completions = {'true' if cfg.proxy.intercept_completions else 'false'}")
    lines.append("")

    th = cfg.thalamus
    lines.append("[thalamus]")
    lines.append(f"mode = {_toml_str(th.mode)}")
    lines.append(f"tier1_bundle_path = {_toml_str(th.tier1_bundle_path)}")
    lines.append(f"tier1_threads = {int(th.tier1_threads)}")
    lines.append(f"tier1_tau_inject = {float(th.tier1_tau_inject):.4g}")
    lines.append(f"tier1_tau_loop = {float(th.tier1_tau_loop):.4g}")
    lines.append(f"tier1_prefilter_ratio = {float(th.tier1_prefilter_ratio):.4g}")
    lines.append(f"tier1_top_k = {int(th.tier1_top_k)}")
    lines.append(f"tier1_timeout_ms = {float(th.tier1_timeout_ms):.4g}")
    lines.append(f"loop_min_streak = {int(th.loop_min_streak)}")
    lines.append(f"loop_min_clause = {int(th.loop_min_clause)}")
    lines.append(f"tier2_gguf_path = {_toml_str(th.tier2_gguf_path)}")
    lines.append(f"tier2_server_url = {_toml_str(th.tier2_server_url)}")
    lines.append(f"tier2_llama_server_bin = {_toml_str(th.tier2_llama_server_bin)}")
    lines.append(f"tier2_ctx_size = {int(th.tier2_ctx_size)}")
    lines.append(f"tier2_cache_reuse = {int(th.tier2_cache_reuse)}")
    if th.tier2_tau_inject is not None:
        lines.append(f"tier2_tau_inject = {float(th.tier2_tau_inject):.4g}")
    if th.tier2_tau_wrap_up is not None:
        lines.append(f"tier2_tau_wrap_up = {float(th.tier2_tau_wrap_up):.4g}")
    lines.append(f"tier2_literal_fallback = {'true' if th.tier2_literal_fallback else 'false'}")
    lines.append(f"tier2_threads = {int(th.tier2_threads)}")
    lines.append(f"tier2_timeout_ms = {float(th.tier2_timeout_ms):.4g}")
    lines.append(f"fallback_to_heuristic = {'true' if th.fallback_to_heuristic else 'false'}")
    lines.append("")
    return "\n".join(lines)


def _derive_models_url(endpoint: str) -> str:
    raw = (endpoint or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/messages"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    if path.endswith("/v1"):
        models_path = f"{path}/models"
    elif path:
        models_path = f"{path}/v1/models" if "/v1" not in path else f"{path}/models"
    else:
        models_path = "/v1/models"
    return urlunparse((parsed.scheme, parsed.netloc, models_path, "", "", ""))


async def probe_locira_server(server_url: str = "") -> dict[str, Any]:
    url = discover_locira_url(server_url)
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=0.75) as client:
            resp = await client.get(f"{url}/v1/brains")
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code < 400:
                data = resp.json()
                brains = data.get("brains") or []
                total_items = sum(int((b.get("stats") or {}).get("items", 0)) for b in brains if isinstance(b, dict))
                return {
                    "reachable": True,
                    "server_url": url,
                    "latency_ms": latency_ms,
                    "brain_count": len(brains),
                    "total_items": total_items,
                    "default_brain": data.get("default_brain", "core"),
                    "error": "",
                }
            return {
                "reachable": False,
                "server_url": url,
                "latency_ms": latency_ms,
                "brain_count": 0,
                "total_items": 0,
                "default_brain": "core",
                "error": f"HTTP {resp.status_code}",
            }
    except Exception as exc:
        return {
            "reachable": False,
            "server_url": url,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "brain_count": 0,
            "total_items": 0,
            "default_brain": "core",
            "error": str(exc),
        }


async def probe_llm_endpoint(endpoint: str, api_key: str = "") -> dict[str, Any]:
    models_url = _derive_models_url(endpoint)
    if not models_url:
        return {"reachable": False, "endpoint": endpoint, "models_url": "", "models": [], "latency_ms": 0.0, "error": "Empty endpoint"}
    headers: dict[str, str] = {}
    key = (
        api_key.strip()
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    )
    if key:
        headers["Authorization"] = f"Bearer {key}"
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(models_url, headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code < 400:
                data = resp.json()
                raw_models = data.get("data") or data.get("models") or []
                models = [
                    str(m.get("id") or m.get("name"))
                    for m in raw_models
                    if isinstance(m, dict) and (m.get("id") or m.get("name"))
                ]
                return {
                    "reachable": True,
                    "endpoint": endpoint,
                    "models_url": models_url,
                    "models": models,
                    "latency_ms": latency_ms,
                    "error": "",
                }
            return {
                "reachable": False,
                "endpoint": endpoint,
                "models_url": models_url,
                "models": [],
                "latency_ms": latency_ms,
                "error": f"HTTP {resp.status_code}",
            }
    except Exception as exc:
        return {
            "reachable": False,
            "endpoint": endpoint,
            "models_url": models_url,
            "models": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": str(exc),
        }


async def discover_local_llms() -> list[dict[str, Any]]:
    async def _probe_one(spec: dict[str, str]) -> dict[str, Any] | None:
        base = spec["base_url"]
        res = await probe_llm_endpoint(f"{base}/chat/completions")
        if not res["reachable"]:
            return None
        mode = spec["default_mode"]
        endpoint = f"{base}/completions" if mode == "local_kv" else f"{base}/chat/completions"
        return {
            "name": spec["name"],
            "base_url": base,
            "endpoint": endpoint,
            "chat_endpoint": f"{base}/chat/completions",
            "completions_endpoint": f"{base}/completions",
            "mode": mode,
            "submode": spec["default_submode"],
            "models": res["models"],
            "latency_ms": res["latency_ms"],
        }

    found = await asyncio.gather(*(_probe_one(p) for p in _LOCAL_LLM_PROBES))
    return [item for item in found if item is not None]


class _AsyncLoopThread:
    """Runs a dedicated asyncio event loop in a background daemon thread for ThreadingHTTPServer."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="callosa-gui-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run_coro(self, coro: Any, timeout: float = 15.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def submit_coro(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def stop(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)


_VALID_LOBES = ("amygdala", "pfc", "basal_ganglia", "neocortex", "temporal", "occipital", "hippocampus")
_VALID_DECISIONS = ("fired", "below_tau", "cooldown", "dedup", "budget", "no_candidates")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


class TelemetryCollector:
    """Thread-safe rolling telemetry aggregator across both Proxy (Hermes/agents) and Studio runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.total_requests: int = 0
            self.proxy_requests: int = 0
            self.studio_requests: int = 0
            self.active_requests: int = 0
            self.total_scans: int = 0
            self.total_intuitions: int = 0
            self.total_conscious_verbs: int = 0
            self.total_upfront_memories: int = 0
            self.total_tool_calls: int = 0
            self.total_errors: int = 0
            self.prefix_resumes: int = 0
            self.bounded_fallbacks: int = 0
            self.last_activity_ts: float | None = None
            self.last_profile: str = ""
            self.last_source: str = ""
            self.scan_latencies_ms: deque[float] = deque(maxlen=200)
            self.request_latencies_ms: deque[float] = deque(maxlen=100)
            self.recent_ratios: deque[dict[str, Any]] = deque(maxlen=60)
            self.recent_events: deque[dict[str, Any]] = deque(maxlen=120)
            self.lobe_counts: dict[str, int] = {l: 0 for l in _VALID_LOBES}
            self.brain_hits: dict[str, int] = {}
            self.decision_counts: dict[str, int] = {d: 0 for d in _VALID_DECISIONS}
            self.profile_counts: dict[str, int] = {}

    def _bump_lobe(self, region: str | None) -> None:
        r = str(region or "").lower()
        if r in self.lobe_counts:
            self.lobe_counts[r] += 1

    def _bump_brain(self, brain: str | None) -> None:
        b = str(brain or "").strip()
        if b:
            self.brain_hits[b] = self.brain_hits.get(b, 0) + 1

    def record_event(self, evt: dict[str, Any], source: str = "proxy") -> None:
        etype = str(evt.get("type") or evt.get("event") or "")
        if not etype:
            return
        src = str(evt.get("source") or source or "proxy")
        profile = str(evt.get("profile") or ("studio" if src == "studio" else "default"))
        ts = float(evt.get("ts") or time.time())
        req_id = str(evt.get("request_id") or evt.get("run_id") or "")

        with self._lock:
            self.last_activity_ts = max(self.last_activity_ts or 0.0, ts)
            self.last_profile = profile
            self.last_source = src

            if etype in {"proxy_request_start", "run_start"}:
                self.total_requests += 1
                if src == "studio":
                    self.studio_requests += 1
                else:
                    self.proxy_requests += 1
                self.active_requests += 1
                self.profile_counts[profile] = self.profile_counts.get(profile, 0) + 1
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": etype,
                        "arm": evt.get("arm"),
                        "summary": str(evt.get("prompt_preview") or f"Started Arm {evt.get('arm', '?')}"),
                    }
                )
            elif etype == "upfront_recall":
                items = evt.get("items") or []
                self.total_upfront_memories += len(items)
                for it in items:
                    if isinstance(it, dict):
                        self._bump_lobe(it.get("region"))
                        self._bump_brain(it.get("brain"))
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": "upfront_recall",
                        "summary": f"Upfront recall: {len(items)} memories",
                    }
                )
            elif etype == "subconscious_scan":
                self.total_scans += 1
                lat = float(evt.get("latency_ms") or 0.0)
                if lat >= 0.0:
                    self.scan_latencies_ms.append(round(lat, 2))
                decision = str(evt.get("decision") or "no_candidates")
                self.decision_counts[decision] = self.decision_counts.get(decision, 0) + 1
                top_brain = evt.get("top_brain")
                ratio = float(evt.get("top_ratio") or 0.0)
                self.recent_ratios.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "clause_index": evt.get("clause_index"),
                        "clause": str(evt.get("clause") or "")[:140],
                        "ratio": round(ratio, 3),
                        "decision": decision,
                        "latency_ms": round(lat, 2),
                        "region": str(evt.get("top_region") or ""),
                        "brain": str(top_brain or ""),
                        "top_id": evt.get("top_id"),
                        "top_title": str(evt.get("top_title") or "")[:100],
                    }
                )
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": "subconscious_scan",
                        "decision": decision,
                        "ratio": round(ratio, 3),
                        "latency_ms": round(lat, 2),
                        "region": str(evt.get("top_region") or ""),
                        "brain": str(top_brain or ""),
                        "summary": str(evt.get("clause") or "")[:120],
                    }
                )
            elif etype == "intuition":
                self.total_intuitions += 1
                self._bump_lobe(evt.get("region"))
                self._bump_brain(evt.get("brain"))
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": "intuition",
                        "memory_id": evt.get("memory_id"),
                        "region": str(evt.get("region") or ""),
                        "brain": str(evt.get("brain") or ""),
                        "ratio": evt.get("normalized_ratio"),
                        "summary": f"#{evt.get('memory_id', '?')} {evt.get('title', '')}",
                    }
                )
            elif etype == "conscious_verb":
                self.total_conscious_verbs += 1
                items = evt.get("items") or []
                for it in items:
                    if isinstance(it, dict):
                        self._bump_lobe(it.get("region"))
                        self._bump_brain(it.get("brain"))
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": "conscious_verb",
                        "op": evt.get("op"),
                        "summary": f"<brain op=\"{evt.get('op', '')}\"/> ({len(items)} hits)",
                    }
                )
            elif etype == "continuation_resume":
                mode = str(evt.get("mode") or "prefix")
                if mode == "prefix":
                    self.prefix_resumes += 1
                else:
                    self.bounded_fallbacks += 1
            elif etype in {"proxy_request_complete", "run_complete"}:
                self.active_requests = max(0, self.active_requests - 1)
                wall = float(evt.get("wall_clock_ms") or 0.0)
                if wall > 0.0:
                    self.request_latencies_ms.append(round(wall, 1))
                self.total_tool_calls += int(evt.get("tool_calls_count") or 0)
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": etype,
                        "wall_clock_ms": round(wall, 1),
                        "summary": f"Completed in {round(wall, 1)}ms",
                    }
                )
            elif etype in {"proxy_request_error", "error", "cancelled"}:
                self.active_requests = max(0, self.active_requests - 1)
                if etype != "cancelled":
                    self.total_errors += 1
                self.recent_events.append(
                    {
                        "ts": ts,
                        "source": src,
                        "profile": profile,
                        "request_id": req_id,
                        "type": etype,
                        "summary": str(evt.get("error") or evt.get("message") or etype),
                    }
                )

    def hydrate_from_traces(self, traces_dir: pathlib.Path, limit_files: int = 20) -> None:
        if not traces_dir.is_dir():
            return
        files = sorted(traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)[-limit_files:]
        for p in files:
            try:
                st_mtime = p.stat().st_mtime
                is_proxy = p.stem.startswith("proxy_")
                src = "proxy" if is_proxy else "studio"
                lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if not lines:
                    continue
                first_rec = json.loads(lines[0])
                prof = str(first_rec.get("profile") or ("default" if is_proxy else "studio"))
                with self._lock:
                    self.total_requests += 1
                    if is_proxy:
                        self.proxy_requests += 1
                    else:
                        self.studio_requests += 1
                    self.profile_counts[prof] = self.profile_counts.get(prof, 0) + 1
                    self.last_activity_ts = max(self.last_activity_ts or 0.0, st_mtime)
                    if not self.last_profile:
                        self.last_profile = prof
                        self.last_source = src
                for ln in lines:
                    rec = json.loads(ln)
                    ev = str(rec.get("event") or "")
                    if ev == "subconscious_scan":
                        self.record_event({"type": "subconscious_scan", "ts": st_mtime, "profile": prof, **rec}, source=src)
                        if rec.get("decision") == "fired":
                            self.record_event(
                                {
                                    "type": "intuition",
                                    "ts": st_mtime,
                                    "profile": prof,
                                    "request_id": rec.get("request_id") or p.stem,
                                    "memory_id": rec.get("top_id"),
                                    "region": rec.get("top_region") or "neocortex",
                                    "brain": rec.get("top_brain") or "",
                                    "title": rec.get("top_title") or "",
                                    "normalized_ratio": rec.get("top_ratio"),
                                },
                                source=src,
                            )
                    elif ev == "conscious_verb":
                        self.record_event(
                            {
                                "type": "conscious_verb",
                                "ts": st_mtime,
                                "profile": prof,
                                "request_id": rec.get("request_id") or p.stem,
                                "op": rec.get("op"),
                                "items": [{"id": rid} for rid in (rec.get("returned_ids") or [])],
                            },
                            source=src,
                        )
            except Exception:
                continue

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            scan_sorted = sorted(self.scan_latencies_ms)
            req_sorted = sorted(self.request_latencies_ms)
            fire_rate = round((self.total_intuitions / self.total_scans) * 100.0, 1) if self.total_scans > 0 else 0.0
            return {
                "kpis": {
                    "total_requests": self.total_requests,
                    "proxy_requests": self.proxy_requests,
                    "studio_requests": self.studio_requests,
                    "active_requests": self.active_requests,
                    "total_scans": self.total_scans,
                    "total_intuitions": self.total_intuitions,
                    "fire_rate_pct": fire_rate,
                    "total_conscious_verbs": self.total_conscious_verbs,
                    "total_upfront_memories": self.total_upfront_memories,
                    "total_tool_calls": self.total_tool_calls,
                    "total_errors": self.total_errors,
                    "prefix_resumes": self.prefix_resumes,
                    "bounded_fallbacks": self.bounded_fallbacks,
                },
                "last_activity": {
                    "ts": self.last_activity_ts,
                    "profile": self.last_profile,
                    "source": self.last_source,
                },
                "scan_latency": {
                    "median_ms": round(_percentile(scan_sorted, 50), 2),
                    "p95_ms": round(_percentile(scan_sorted, 95), 2),
                    "min_ms": round(scan_sorted[0], 2) if scan_sorted else 0.0,
                    "max_ms": round(scan_sorted[-1], 2) if scan_sorted else 0.0,
                    "last_ms": self.scan_latencies_ms[-1] if self.scan_latencies_ms else 0.0,
                    "series": list(self.scan_latencies_ms),
                },
                "request_latency": {
                    "median_ms": round(_percentile(req_sorted, 50), 1),
                    "p95_ms": round(_percentile(req_sorted, 95), 1),
                    "last_ms": self.request_latencies_ms[-1] if self.request_latencies_ms else 0.0,
                },
                "lobe_counts": dict(self.lobe_counts),
                "brain_hits": dict(sorted(self.brain_hits.items(), key=lambda kv: kv[1], reverse=True)),
                "decision_counts": dict(self.decision_counts),
                "profile_counts": dict(sorted(self.profile_counts.items(), key=lambda kv: kv[1], reverse=True)),
                "recent_ratios": list(self.recent_ratios),
                "recent_events": list(reversed(self.recent_events)),
            }


class GuiAppState:
    """Shared state across HTTP request handler threads."""

    def __init__(
        self,
        workspace_root: pathlib.Path,
        default_config_path: str = "configs/default.toml",
        hermes_home: pathlib.Path | None = None,
        auto_discover_proxy: bool = True,
    ) -> None:
        self.workspace_root = workspace_root
        self.configs_dir = workspace_root / "configs"
        self.traces_dir = workspace_root / "traces"
        self.default_config_path = default_config_path
        self.hermes_home = hermes_home
        self.self_port: int | None = None
        self.loop_thread = _AsyncLoopThread()
        self._lock = threading.Lock()
        self.sessions: dict[str, WorkingMemory] = {}
        self.active_runs: dict[str, asyncio.Event] = {}

        # Live in-between proxy state + event bus
        self.proxy_state_path = self.configs_dir / "proxy_state.json"
        self.proxy_arm: int = 3
        self.proxy_config: CallosaConfig = CallosaConfig.load(self.workspace_root / self.default_config_path)
        self.proxy_mounted_brains: list[str] = list(self.proxy_config.locira.default_layers)
        self.proxy_api_key: str = ""
        self.profile_brains: dict[str, list[str]] = {}
        self.direct_urls: dict[str, str] = {}
        self.recent_proxy_events: deque[dict[str, Any]] = deque(maxlen=150)
        self.proxy_subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self.telemetry = TelemetryCollector()
        self.telemetry.hydrate_from_traces(self.traces_dir)

        self._init_proxy_state(auto_discover=auto_discover_proxy)

    def _init_proxy_state(self, auto_discover: bool = True) -> None:
        loaded_from_disk = False
        if self.proxy_state_path.is_file():
            try:
                raw = json.loads(self.proxy_state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if "arm" in raw and int(raw["arm"]) in {0, 1, 2, 3, 4}:
                        self.proxy_arm = int(raw["arm"])
                    if isinstance(raw.get("mounted_brains"), list):
                        self.proxy_mounted_brains = [str(b) for b in raw["mounted_brains"] if str(b).strip()]
                    if isinstance(raw.get("config"), dict):
                        self.proxy_config = CallosaConfig.model_validate(raw["config"])
                    if isinstance(raw.get("profile_brains"), dict):
                        self.profile_brains = {
                            str(k): [str(b) for b in v if str(b).strip()]
                            for k, v in raw["profile_brains"].items()
                            if isinstance(v, list)
                        }
                    if isinstance(raw.get("direct_urls"), dict):
                        self.direct_urls = {str(k): str(v) for k, v in raw["direct_urls"].items()}
                    loaded_from_disk = True
            except Exception:
                pass

        if not auto_discover:
            return
        try:
            endpoint_is_default_8080 = ":8080" in (self.proxy_config.transport.endpoint or "")
            if loaded_from_disk:
                if not endpoint_is_default_8080:
                    return
                llms = self.loop_thread.run_coro(discover_local_llms(), timeout=2.5)
                if llms and not any(":8080" in l.get("base_url", "") for l in llms):
                    best = llms[0]
                    self.proxy_config.transport.mode = best["mode"]
                    self.proxy_config.transport.submode = best["submode"]
                    self.proxy_config.transport.endpoint = best["endpoint"]
                    if best.get("models") and (not self.proxy_config.transport.model or self.proxy_config.transport.model == "local"):
                        self.proxy_config.transport.model = best["models"][0]
                    self.save_proxy_state()
                return

            async def _probe():
                return await asyncio.gather(probe_locira_server(), discover_local_llms())

            loc, llms = self.loop_thread.run_coro(_probe(), timeout=2.5)
            if llms and endpoint_is_default_8080:
                has_8080 = any(":8080" in l.get("base_url", "") for l in llms)
                if not has_8080:
                    best = llms[0]
                    self.proxy_config.transport.mode = best["mode"]
                    self.proxy_config.transport.submode = best["submode"]
                    self.proxy_config.transport.endpoint = best["endpoint"]
                    if best.get("models"):
                        self.proxy_config.transport.model = best["models"][0]
            if loc.get("reachable"):
                self.proxy_config.locira.server_url = loc["server_url"]
                if loc.get("default_brain"):
                    self.proxy_mounted_brains = [str(loc["default_brain"])]
        except Exception:
            pass

    def save_proxy_state(self) -> None:
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "arm": self.proxy_arm,
                "mounted_brains": list(self.proxy_mounted_brains),
                "config": self.proxy_config.model_dump(),
                "profile_brains": self.profile_brains,
                "direct_urls": self.direct_urls,
            }
        self.proxy_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_proxy_state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "arm": self.proxy_arm,
                "mounted_brains": list(self.proxy_mounted_brains),
                "config": self.proxy_config.model_dump(),
                "profile_brains": dict(self.profile_brains),
                "direct_urls": dict(self.direct_urls),
                "upstream_base": derive_upstream_base(self.proxy_config.transport.endpoint),
                "proxy_port": self.self_port,
            }

    def publish_proxy_event(self, evt: dict[str, Any]) -> None:
        enriched = {"ts": time.time(), **evt}
        self.telemetry.record_event(enriched, source=str(enriched.get("source") or "proxy"))
        with self._lock:
            self.recent_proxy_events.append(enriched)
            subs = list(self.proxy_subscribers)
        for q in subs:
            try:
                q.put_nowait(enriched)
            except Exception:
                pass

    def subscribe_proxy_events(self) -> tuple[queue.Queue[dict[str, Any]], list[dict[str, Any]]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._lock:
            self.proxy_subscribers.add(q)
            history = list(self.recent_proxy_events)
        return q, history

    def unsubscribe_proxy_events(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self.proxy_subscribers.discard(q)

    def list_profiles(self) -> list[str]:
        if not self.configs_dir.exists():
            return ["default"]
        profiles = sorted(p.stem for p in self.configs_dir.glob("*.toml"))
        return profiles or ["default"]

    def load_profile(self, profile: str) -> CallosaConfig:
        if not _PROFILE_RE.match(profile):
            raise ValueError("Invalid profile name")
        target = self.configs_dir / f"{profile}.toml"
        if target.exists():
            return CallosaConfig.load(target)
        return CallosaConfig.load(self.workspace_root / self.default_config_path)

    def save_profile(self, profile: str, cfg: CallosaConfig) -> pathlib.Path:
        if not _PROFILE_RE.match(profile):
            raise ValueError("Profile name must match ^[a-zA-Z0-9_-]{1,64}$")
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        target = self.configs_dir / f"{profile}.toml"
        target.write_text(config_to_toml(cfg), encoding="utf-8")
        return target

    def get_or_create_wm(
        self,
        session_id: str,
        prompt: str,
        mounted_brains: list[str],
        reset_session: bool = False,
    ) -> WorkingMemory:
        with self._lock:
            if reset_session or session_id not in self.sessions:
                wm = WorkingMemory.from_prompt(prompt, mounted_brains=mounted_brains)
                self.sessions[session_id] = wm
                return wm
            wm = self.sessions[session_id]
            wm.goal = prompt.strip()[:180]
            wm.mounted_brains = list(mounted_brains)
            for ent in reversed(extract_entities(prompt, limit=4)):
                if ent.lower() not in [e.lower() for e in wm.entity_anchors]:
                    wm.entity_anchors.insert(0, ent)
            wm.entity_anchors = wm.entity_anchors[:6]
            return wm

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self.sessions.pop(session_id, None)

    def register_run(self, session_id: str, cancel_event: asyncio.Event) -> None:
        with self._lock:
            prev = self.active_runs.get(session_id)
            if prev is not None:
                self.loop_thread._loop.call_soon_threadsafe(prev.set)
            self.active_runs[session_id] = cancel_event

    def unregister_run(self, session_id: str, cancel_event: asyncio.Event) -> None:
        with self._lock:
            if self.active_runs.get(session_id) is cancel_event:
                self.active_runs.pop(session_id, None)

    def cancel_run(self, session_id: str) -> bool:
        with self._lock:
            ev = self.active_runs.get(session_id)
        if ev is None:
            return False
        self.loop_thread._loop.call_soon_threadsafe(ev.set)
        return True


def _build_runtime_transport(cfg: CallosaConfig, api_key: str = ""):
    mode = (cfg.transport.mode or "mock").lower()
    if mode == "local_kv":
        return LocalKVTransport(cfg.transport)
    if mode == "universal_api":
        return UniversalAPITransport(cfg.transport, api_key=api_key or None)
    return build_demo_mock_transport()


def _resolve_db_paths(cfg: CallosaConfig, workspace_root: pathlib.Path, auto_create_demo: bool = False) -> list[str]:
    paths: list[str] = []
    if cfg.locira.permanent_db_path:
        p = pathlib.Path(cfg.locira.permanent_db_path)
        if not p.is_absolute():
            p = workspace_root / p
        paths.append(str(p))
    if cfg.locira.project_db_path:
        p = pathlib.Path(cfg.locira.project_db_path)
        if not p.is_absolute():
            p = workspace_root / p
        if auto_create_demo and not p.exists():
            create_demo_brain(str(p))
        paths.append(str(p))
    return paths


class CallosaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "CallosaStudio/0.3"

    def __init__(self, *args: Any, state: GuiAppState, **kwargs: Any) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal quiet unless CALLOSA_GUI_DEBUG is enabled
        if os.getenv("CALLOSA_GUI_DEBUG"):
            super().log_message(format, *args)

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            raise ValueError("Invalid Content-Length")
        if length <= 0:
            return {}
        if length > 16 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")
        return data

    def _callosa_base_url(self) -> str:
        host_hdr = self.headers.get("Host")
        if host_hdr:
            return f"http://{host_hdr}"
        port = self.state.self_port or 8788
        return f"http://127.0.0.1:{port}"

    @staticmethod
    def _parse_openai_route(path: str) -> tuple[str, str] | None:
        m = re.match(r"^/p/([a-zA-Z0-9_-]{1,64})(/v1(?:/.*)?)$", path)
        if m:
            return m.group(1), m.group(2)
        if path == "/v1" or path.startswith("/v1/"):
            return "default", path
        return None

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/")
        if not clean:
            clean = "index.html"
        target = (_STATIC_DIR / clean).resolve()
        static_root = _STATIC_DIR.resolve()
        if static_root not in target.parents and target != static_root:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path")
            return
        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Asset not found: {clean}")
            return
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, mime or "application/octet-stream", target.read_bytes())

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return

        try:
            openai_route = self._parse_openai_route(path)
            if openai_route is not None:
                profile, sub_path = openai_route
                self._handle_openai_get(profile, sub_path, parsed.query)
            elif path == "/api/status":
                self._handle_status()
            elif path == "/api/config":
                profile = (qs.get("profile") or ["default"])[0]
                cfg = self.state.load_profile(profile)
                self._send_json(HTTPStatus.OK, {"profile": profile, "config": cfg.model_dump()})
            elif path == "/api/brains":
                self._handle_brains(qs)
            elif path == "/api/proxy/state":
                self._send_json(HTTPStatus.OK, self.state.get_proxy_state_dict())
            elif path == "/api/proxy/events":
                self._handle_proxy_events_sse()
            elif path == "/api/telemetry":
                self._send_json(HTTPStatus.OK, self.state.telemetry.snapshot())
            elif path == "/api/hermes/profiles":
                profiles = list_hermes_profiles(
                    hermes_home=self.state.hermes_home,
                    callosa_base=self._callosa_base_url(),
                    saved_overrides=self.state.profile_brains,
                )
                self._send_json(HTTPStatus.OK, {"profiles": profiles, "callosa_base": self._callosa_base_url()})
            elif path == "/api/trainer/status":
                self._proxy_locira_trainer("GET", "/v1/trainer/status")
            elif path == "/api/trainer/log":
                self._proxy_locira_trainer("GET", "/v1/trainer/log", query_str=parsed.query)
            elif path == "/api/traces":
                self._handle_list_traces()
            elif path.startswith("/api/traces/"):
                run_id = path[len("/api/traces/"):]
                self._handle_get_trace(run_id)
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
            return

        try:
            openai_route = self._parse_openai_route(path)
            if openai_route is not None:
                profile, sub_path = openai_route
                self._handle_openai_post(profile, sub_path, body)
            elif path == "/api/config/save":
                self._handle_save_config(body)
            elif path == "/api/proxy/state":
                self._handle_update_proxy_state(body)
            elif path == "/api/telemetry/reset":
                self.state.telemetry.reset()
                self._send_json(HTTPStatus.OK, self.state.telemetry.snapshot())
            elif path == "/api/hermes/route":
                self._handle_hermes_route(body)
            elif path == "/api/hermes/profile-brains":
                self._handle_hermes_profile_brains(body)
            elif path == "/api/trainer/start":
                self._proxy_locira_trainer("POST", "/v1/trainer/start", body=body, timeout=35.0)
            elif path == "/api/trainer/stop":
                self._proxy_locira_trainer("POST", "/v1/trainer/stop", body=body)
            elif path == "/api/trainer/plug":
                self._proxy_locira_trainer("POST", "/v1/trainer/plug", body=body, timeout=35.0)
            elif path == "/api/trainer/import-brain":
                self._proxy_locira_trainer("POST", "/v1/trainer/import-brain", body=body, timeout=35.0)
            elif path == "/api/trainer/seed":
                self._handle_trainer_seed(body)
            elif path == "/api/probe-locira":
                server_url = str(body.get("server_url") or "")
                res = self.state.loop_thread.run_coro(probe_locira_server(server_url), timeout=3.0)
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/probe-llm":
                endpoint = str(body.get("endpoint") or "")
                api_key = str(body.get("api_key") or "")
                res = self.state.loop_thread.run_coro(probe_llm_endpoint(endpoint, api_key), timeout=4.0)
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/recall-test":
                self._handle_recall_test(body)
            elif path == "/api/demo-brain/init":
                raw_db = str(body.get("db_path") or "./.locira/demo_memory.db")
                db_path = pathlib.Path(raw_db)
                if not db_path.is_absolute():
                    db_path = self.state.workspace_root / db_path
                create_demo_brain(str(db_path))
                self._send_json(HTTPStatus.OK, {"ok": True, "db_path": str(db_path)})
            elif path == "/api/run/stream":
                self._handle_run_stream(body)
            elif path == "/api/run/cancel":
                session_id = str(body.get("session_id") or "default")
                cancelled = self.state.cancel_run(session_id)
                self._send_json(HTTPStatus.OK, {"cancelled": cancelled})
            elif path == "/api/session/reset":
                session_id = str(body.get("session_id") or "default")
                self.state.reset_session(session_id)
                self._send_json(HTTPStatus.OK, {"ok": True})
            elif path == "/api/credit":
                self._handle_credit(body)
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _handle_status(self) -> None:
        async def _gather():
            locira_res, llm_list = await asyncio.gather(
                probe_locira_server(),
                discover_local_llms(),
            )
            return locira_res, llm_list

        locira_status, local_llms = self.state.loop_thread.run_coro(_gather(), timeout=5.0)
        demo_db = self.state.workspace_root / ".locira" / "demo_memory.db"
        self._send_json(
            HTTPStatus.OK,
            {
                "locira": locira_status,
                "local_llms": local_llms,
                "env_keys": {
                    "OPENAI_API_KEY": bool(os.getenv("OPENAI_API_KEY")),
                    "OPENROUTER_API_KEY": bool(os.getenv("OPENROUTER_API_KEY")),
                    "ANTHROPIC_API_KEY": bool(os.getenv("ANTHROPIC_API_KEY")),
                },
                "profiles": self.state.list_profiles(),
                "demo_db_exists": demo_db.exists(),
                "demo_db_path": "./.locira/demo_memory.db",
            },
        )

    def _handle_save_config(self, body: dict[str, Any]) -> None:
        profile = str(body.get("profile_name") or "default").strip()
        raw_cfg = body.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError("Missing config object")
        cfg = CallosaConfig.model_validate(raw_cfg)
        saved_path = self.state.save_profile(profile, cfg)
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "profile": profile,
                "path": str(saved_path),
                "profiles": self.state.list_profiles(),
            },
        )

    def _handle_brains(self, qs: dict[str, list[str]]) -> None:
        cfg = self.state.load_profile((qs.get("profile") or ["default"])[0])
        if qs.get("server_url"):
            cfg.locira.server_url = qs["server_url"][0]
        if qs.get("backend"):
            cfg.locira.backend = qs["backend"][0]
        if qs.get("project_db"):
            cfg.locira.project_db_path = qs["project_db"][0]
        if qs.get("permanent_db"):
            cfg.locira.permanent_db_path = qs["permanent_db"][0]

        db_paths = _resolve_db_paths(cfg, self.state.workspace_root, auto_create_demo=False)

        async def _list():
            bridge = LociraBridge(cfg.locira, db_paths=db_paths or None)
            try:
                return await bridge.list_brains()
            finally:
                await bridge.aclose()

        info = self.state.loop_thread.run_coro(_list(), timeout=4.0)
        self._send_json(HTTPStatus.OK, info)

    def _handle_recall_test(self, body: dict[str, Any]) -> None:
        query = str(body.get("query") or "").strip()
        if not query:
            raise ValueError("Query cannot be empty")
        brains = [str(b) for b in (body.get("brains") or []) if str(b).strip()]
        top_k = max(1, min(20, int(body.get("top_k") or 6)))
        cfg = CallosaConfig.model_validate({"locira": body.get("locira") or {}})
        db_paths = _resolve_db_paths(cfg, self.state.workspace_root, auto_create_demo=False)

        async def _recall():
            bridge = LociraBridge(cfg.locira, db_paths=db_paths or None)
            try:
                t0 = time.perf_counter()
                cands = await bridge.recall(query=query, brains=brains or None, top_k=top_k)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "query": query,
                    "brains": brains or cfg.locira.default_layers,
                    "latency_ms": elapsed_ms,
                    "results": [
                        {
                            "id": c.item.id,
                            "brain": c.item.brain,
                            "region": c.item.region,
                            "stage": c.item.stage,
                            "trust_score": c.item.trust_score,
                            "badge": c.item.epistemic_badge(),
                            "title": c.item.title,
                            "content": c.item.content,
                            "tags": c.item.tags,
                            "similarity": round(float(c.similarity), 3),
                        }
                        for c in cands
                    ],
                }
            finally:
                await bridge.aclose()

        res = self.state.loop_thread.run_coro(_recall(), timeout=6.0)
        self._send_json(HTTPStatus.OK, res)

    def _handle_credit(self, body: dict[str, Any]) -> None:
        run_id = str(body.get("run_id") or "").strip()
        verdict = str(body.get("verdict") or "pass").strip().lower()
        if verdict not in {"pass", "fail"}:
            raise ValueError("verdict must be 'pass' or 'fail'")
        if not run_id:
            raise ValueError("Missing run_id")
        raw_injections = body.get("injections") or []
        injections = [InjectedEvent.model_validate(inj) for inj in raw_injections]
        think_text = str(body.get("think_text") or "")
        cfg = CallosaConfig.model_validate({"locira": body.get("locira") or {}})
        db_paths = _resolve_db_paths(cfg, self.state.workspace_root, auto_create_demo=False)

        async def _credit():
            bridge = LociraBridge(cfg.locira, db_paths=db_paths or None)
            try:
                logger = AttributionLogger(trace_dir=self.state.traces_dir)
                return await logger.finalize_episode(
                    run_id=run_id,
                    injections=injections,
                    full_think_text=think_text,
                    episode_verdict=verdict,
                    bridge=bridge,
                )
            finally:
                await bridge.aclose()

        records = self.state.loop_thread.run_coro(_credit(), timeout=6.0)
        self._send_json(HTTPStatus.OK, {"ok": True, "feedback": records})

    def _handle_list_traces(self) -> None:
        tdir = self.state.traces_dir
        if not tdir.exists():
            self._send_json(HTTPStatus.OK, {"traces": []})
            return
        files = sorted(tdir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]
        traces: list[dict[str, Any]] = []
        for p in files:
            st = p.stat()
            lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            traces.append(
                {
                    "run_id": p.stem,
                    "filename": p.name,
                    "mtime": st.st_mtime,
                    "size_bytes": st.st_size,
                    "event_count": len(lines),
                }
            )
        self._send_json(HTTPStatus.OK, {"traces": traces})

    def _handle_get_trace(self, raw_id: str) -> None:
        clean_id = raw_id[:-6] if raw_id.endswith(".jsonl") else raw_id
        if not _TRACE_ID_RE.match(clean_id):
            raise ValueError("Invalid trace run_id")
        target = (self.state.traces_dir / f"{clean_id}.jsonl").resolve()
        traces_root = self.state.traces_dir.resolve()
        if traces_root not in target.parents:
            raise ValueError("Invalid trace path")
        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Trace not found: {clean_id}")
            return
        events: list[dict[str, Any]] = []
        for idx, line in enumerate(target.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                events.append({"idx": idx, **json.loads(line)})
            except json.JSONDecodeError:
                events.append({"idx": idx, "event": "parse_error", "raw": line})
        self._send_json(HTTPStatus.OK, {"run_id": clean_id, "events": events})

    def _handle_run_stream(self, body: dict[str, Any]) -> None:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty")
        arm = int(body.get("arm") if body.get("arm") is not None else 3)
        if arm not in {0, 1, 2, 3, 4}:
            raise ValueError("arm must be 0, 1, 2, 3, or 4")
        cfg = CallosaConfig.model_validate(body.get("config") or {})
        mounted_brains = [str(b) for b in (body.get("mounted_brains") or cfg.locira.default_layers) if str(b).strip()]
        if not mounted_brains:
            mounted_brains = list(cfg.locira.default_layers)
        api_key = str(body.get("api_key") or "")
        session_id = str(body.get("session_id") or "default")
        reset_session = bool(body.get("reset_session", False))

        wm = self.state.get_or_create_wm(session_id, prompt, mounted_brains, reset_session=reset_session)
        auto_demo = (cfg.transport.mode or "").lower() == "mock"
        db_paths = _resolve_db_paths(cfg, self.state.workspace_root, auto_create_demo=auto_demo)

        event_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        async def _execute_run() -> None:
            cancel_event = asyncio.Event()
            self.state.register_run(session_id, cancel_event)
            bridge = LociraBridge(cfg.locira, db_paths=db_paths or None)
            try:
                transport = _build_runtime_transport(cfg, api_key=api_key)
                attribution = AttributionLogger(trace_dir=self.state.traces_dir)
                runtime = CallosaRuntime(cfg, bridge, transport, attribution=attribution)

                def _on_event(evt: dict[str, Any]) -> None:
                    event_q.put(evt)
                    if evt.get("type") in {
                        "run_start",
                        "upfront_recall",
                        "subconscious_scan",
                        "intuition",
                        "conscious_verb",
                        "run_complete",
                        "cancelled",
                        "error",
                    }:
                        self.state.publish_proxy_event(
                            {
                                "source": "studio",
                                "profile": "studio",
                                "request_id": evt.get("run_id") or session_id,
                                **evt,
                            }
                        )

                await runtime.run(
                    prompt=prompt,
                    arm=arm,
                    mounted_brains=mounted_brains,
                    working_memory=wm,
                    on_event=_on_event,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                err_evt = {"type": "error", "message": str(exc)}
                event_q.put(err_evt)
                self.state.publish_proxy_event(
                    {"source": "studio", "profile": "studio", "request_id": session_id, **err_evt}
                )
            finally:
                self.state.unregister_run(session_id, cancel_event)
                await bridge.aclose()
                event_q.put(None)

        fut = self.state.loop_thread.submit_coro(_execute_run())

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
                    evt = event_q.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    if fut.done():
                        break
                    continue
                if evt is None:
                    break
                payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.state.cancel_run(session_id)

    def _handle_update_proxy_state(self, body: dict[str, Any]) -> None:
        with self.state._lock:
            if "arm" in body and body["arm"] is not None:
                arm = int(body["arm"])
                if arm not in {0, 1, 2, 3, 4}:
                    raise ValueError("arm must be 0..4")
                self.state.proxy_arm = arm
            if "mounted_brains" in body and isinstance(body["mounted_brains"], list):
                self.state.proxy_mounted_brains = [str(b) for b in body["mounted_brains"] if str(b).strip()]
            if "config" in body and isinstance(body["config"], dict):
                self.state.proxy_config = CallosaConfig.model_validate(body["config"])
            if "api_key" in body and isinstance(body["api_key"], str):
                self.state.proxy_api_key = body["api_key"]
            if "profile_brains" in body and isinstance(body["profile_brains"], dict):
                self.state.profile_brains = {
                    str(k): [str(b) for b in v if str(b).strip()]
                    for k, v in body["profile_brains"].items()
                    if isinstance(v, list)
                }
        self.state.save_proxy_state()
        self._send_json(HTTPStatus.OK, self.state.get_proxy_state_dict())

    def _handle_hermes_route(self, body: dict[str, Any]) -> None:
        profile_name = str(body.get("profile_name") or "").strip()
        enable_callosa = bool(body.get("enable_callosa", True))
        callosa_base = self._callosa_base_url()
        fallback_direct = derive_upstream_base(self.state.proxy_config.transport.endpoint) or "http://127.0.0.1:8000/v1"

        existing = list_hermes_profiles(
            hermes_home=self.state.hermes_home,
            callosa_base=callosa_base,
            saved_overrides=self.state.profile_brains,
        )
        targets = [p["name"] for p in existing] if profile_name == "__all__" else [profile_name]
        by_name = {p["name"]: p for p in existing}

        results: list[dict[str, Any]] = []
        for pname in targets:
            if pname not in by_name:
                raise ValueError(f"Unknown Hermes profile: {pname}")
            cur_info = by_name[pname]
            if enable_callosa and not cur_info["routed_via_callosa"] and cur_info["base_url"]:
                with self.state._lock:
                    self.state.direct_urls[pname] = cur_info["base_url"]
            direct_url = self.state.direct_urls.get(pname) or fallback_direct
            if "127.0.0.1:8788" in direct_url or f":{self.state.self_port}" in direct_url:
                direct_url = fallback_direct
            if (
                enable_callosa
                and ":8080" in (self.state.proxy_config.transport.endpoint or "")
                and direct_url
                and ":8080" not in direct_url
                and "127.0.0.1:8788" not in direct_url
                and (not self.state.self_port or f":{self.state.self_port}" not in direct_url)
            ):
                with self.state._lock:
                    self.state.proxy_config.transport.endpoint = f"{direct_url.rstrip('/')}/chat/completions"
                    self.state.proxy_config.transport.mode = "universal_api"
            res = set_hermes_profile_route(
                profile_name=pname,
                enable_callosa=enable_callosa,
                callosa_base=callosa_base,
                direct_url=direct_url,
                hermes_home=self.state.hermes_home,
            )
            results.append(res)

        self.state.save_proxy_state()
        updated_profiles = list_hermes_profiles(
            hermes_home=self.state.hermes_home,
            callosa_base=callosa_base,
            saved_overrides=self.state.profile_brains,
        )
        self._send_json(HTTPStatus.OK, {"ok": True, "results": results, "profiles": updated_profiles})

    def _handle_hermes_profile_brains(self, body: dict[str, Any]) -> None:
        profile_name = str(body.get("profile_name") or "").strip()
        if not _PROFILE_RE.match(profile_name):
            raise ValueError("Invalid profile_name")
        brains = body.get("brains")
        with self.state._lock:
            if not brains:
                self.state.profile_brains.pop(profile_name, None)
            elif isinstance(brains, list):
                cleaned = [str(b).strip() for b in brains if str(b).strip()]
                if cleaned:
                    self.state.profile_brains[profile_name] = cleaned
                else:
                    self.state.profile_brains.pop(profile_name, None)
            else:
                raise ValueError("brains must be a list or null")
        self.state.save_proxy_state()
        self._send_json(HTTPStatus.OK, {"ok": True, "profile_brains": dict(self.state.profile_brains)})

    def _locira_base_url(self) -> str:
        with self.state._lock:
            url = (self.state.proxy_config.locira.server_url or "").strip()
        if not url:
            url = "http://127.0.0.1:8777"
        return url.rstrip("/")

    def _proxy_locira_trainer(
        self,
        method: str,
        locira_path: str,
        query_str: str = "",
        body: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> None:
        base = self._locira_base_url()
        target_url = f"{base}{locira_path}"
        if query_str:
            target_url += f"?{query_str}"

        async def _fwd():
            async with httpx.AsyncClient(timeout=timeout) as client:
                if method == "GET":
                    return await client.get(target_url, headers={"Accept": "application/json"})
                return await client.post(
                    target_url,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    json=body if body is not None else {},
                )

        try:
            resp = self.state.loop_thread.run_coro(_fwd(), timeout=timeout + 2.0)
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"ok": False, "error": f"Locira server unreachable at {base}: {exc}"},
            )
            return

        ctype = resp.headers.get("content-type", "application/json; charset=utf-8")
        self._send_bytes(resp.status_code, ctype, resp.content)

    def _handle_trainer_seed(self, body: dict[str, Any]) -> None:
        question = str(body.get("question") or "").strip()
        if not question:
            raise ValueError("question is required")
        brain = str(body.get("brain") or "").strip()
        topic_path = str(body.get("topic_path") or "").strip()
        if not topic_path and brain:
            slug = brain[len("trainer:"):] if brain.startswith("trainer:") else brain
            topic_path = f"{slug}/curiosity"
        query_str = f"brain={quote(brain, safe=':')}" if brain else ""
        payload: dict[str, Any] = {"question": question, "depth": int(body.get("depth") or 0)}
        if topic_path:
            payload["topic_path"] = topic_path
        self._proxy_locira_trainer("POST", "/v1/curiosity/seed", query_str=query_str, body=payload)

    def _handle_proxy_events_sse(self) -> None:
        q, history = self.state.subscribe_proxy_events()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            for evt in history[-40:]:
                payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(payload)
            self.wfile.flush()

            while True:
                try:
                    evt = q.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.state.unsubscribe_proxy_events(q)

    def _proxy_upstream_passthru(self, method: str, sub_path: str, query_str: str = "", body: dict[str, Any] | None = None) -> None:
        with self.state._lock:
            cfg = self.state.proxy_config
            api_key = self.state.proxy_api_key
        upstream_base = derive_upstream_base(cfg.transport.endpoint)
        if not upstream_base:
            raise ValueError("Upstream endpoint not configured")
        rel = sub_path[len("/v1"):] if sub_path.startswith("/v1") else sub_path
        target_url = f"{upstream_base}{rel}"
        if query_str:
            target_url += f"?{query_str}"

        headers: dict[str, str] = {}
        auth_hdr = self.headers.get("Authorization", "")
        key = api_key.strip() or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY") or ""
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif auth_hdr:
            headers["Authorization"] = auth_hdr

        async def _fwd():
            async with httpx.AsyncClient(timeout=30.0) as client:
                if method == "GET":
                    return await client.get(target_url, headers=headers)
                return await client.post(target_url, headers={**headers, "Content-Type": "application/json"}, json=body or {})

        resp = self.state.loop_thread.run_coro(_fwd(), timeout=35.0)
        ctype = resp.headers.get("content-type", "application/json; charset=utf-8")
        self._send_bytes(resp.status_code, ctype, resp.content)

    def _handle_openai_get(self, profile: str, sub_path: str, query_str: str) -> None:
        with self.state._lock:
            cfg = self.state.proxy_config
        if sub_path == "/v1/models" and (cfg.transport.mode or "").lower() == "mock":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cfg.transport.model or "callosa-mock",
                            "object": "model",
                            "owned_by": "callosa",
                        }
                    ],
                },
            )
            return
        self._proxy_upstream_passthru("GET", sub_path, query_str=query_str)

    def _handle_openai_post(self, profile: str, sub_path: str, body: dict[str, Any]) -> None:
        with self.state._lock:
            cfg = self.state.proxy_config.model_copy(deep=True)
            arm = self.state.proxy_arm
            mounted_brains = (
                list(self.state.profile_brains[profile])
                if profile in self.state.profile_brains
                else list(self.state.proxy_mounted_brains)
            )
            api_key = self.state.proxy_api_key
            self_port = self.state.self_port

        is_chat = sub_path == "/v1/chat/completions"
        is_text_cmpl = sub_path == "/v1/completions" and bool(cfg.proxy.intercept_completions) and arm > 0 and (cfg.transport.mode or "").lower() != "mock"
        if not is_chat and not is_text_cmpl:
            self._proxy_upstream_passthru("POST", sub_path, body=body)
            return

        auto_demo = (cfg.transport.mode or "").lower() == "mock"
        db_paths = _resolve_db_paths(cfg, self.state.workspace_root, auto_create_demo=auto_demo)
        auth_header = self.headers.get("Authorization", "")

        proxy = OpenAICognitiveProxy(
            config=cfg,
            mounted_brains=mounted_brains,
            arm=arm,
            upstream_base_url=cfg.transport.endpoint,
            api_key=api_key,
            db_paths=db_paths or None,
            traces_dir=self.state.traces_dir,
            on_event=self.state.publish_proxy_event,
            self_port=self_port,
        )

        if not body.get("stream", False):
            coro = (
                proxy.complete_chat_non_streaming(body, profile=profile, auth_header=auth_header)
                if is_chat
                else proxy.complete_text_non_streaming(body, profile=profile, auth_header=auth_header)
            )
            result = self.state.loop_thread.run_coro(coro, timeout=600.0)
            self._send_json(HTTPStatus.OK, result)
            return

        chunk_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        async def _produce() -> None:
            try:
                gen = (
                    proxy.stream_chat_completion(body, profile=profile, auth_header=auth_header)
                    if is_chat
                    else proxy.stream_text_completion(body, profile=profile, auth_header=auth_header)
                )
                async for ch in gen:
                    chunk_q.put({"kind": "chunk", "data": ch})
            except Exception as exc:
                chunk_q.put({"kind": "error", "message": str(exc)})
            finally:
                chunk_q.put(None)

        fut = self.state.loop_thread.submit_coro(_produce())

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
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    if fut.done():
                        break
                    continue
                if item is None:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
                if item.get("kind") == "error":
                    err_payload = {"error": {"message": item["message"], "type": "proxy_error"}}
                    self.wfile.write(f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    break
                payload = f"data: {json.dumps(item['data'], ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class CallosaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], state: GuiAppState) -> None:
        self.state = state
        handler_cls = partial(CallosaRequestHandler, state=state)
        super().__init__(server_address, handler_cls)
        self.state.self_port = int(self.server_address[1])

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.state.loop_thread.stop()


def create_gui_server(
    host: str = "127.0.0.1",
    port: int = 8788,
    default_config: str = "configs/default.toml",
    workspace_root: pathlib.Path | None = None,
    hermes_home: pathlib.Path | None = None,
    auto_discover_proxy: bool = True,
) -> CallosaHTTPServer:
    root = workspace_root or pathlib.Path.cwd()
    state = GuiAppState(
        workspace_root=root,
        default_config_path=default_config,
        hermes_home=hermes_home,
        auto_discover_proxy=auto_discover_proxy,
    )
    return CallosaHTTPServer((host, port), state)


def serve_gui(
    host: str = "127.0.0.1",
    port: int = 8788,
    default_config: str = "configs/default.toml",
    open_browser: bool = True,
) -> None:
    server = create_gui_server(host=host, port=port, default_config=default_config)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Callosa Studio running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Callosa Studio...")
    finally:
        server.shutdown()
        server.server_close()
