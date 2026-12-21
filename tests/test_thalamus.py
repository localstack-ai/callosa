from __future__ import annotations

import asyncio
import http.server
import json
import pathlib
import threading
import tomllib
from typing import Any

import pytest

from callosa import __version__
from callosa.config import CallosaConfig
from callosa.gui_server import config_to_toml
from callosa.locira_bridge import init_sqlite_brain
from callosa.models import MemoryItem
from callosa.prompts import get_inner_voice_header
from callosa.proxy import (
    OpenAICognitiveProxy,
    _detect_newly_completed_verb,
    _strip_injected_memory_blocks,
    reset_session_dedup_cache,
)
from callosa.thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    ThalamusDecision,
    ThalamusScore,
)
from callosa.verbs import format_distilled_inner_voice, format_intuition_inner_voice


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _make_sample_db(tmp_path: pathlib.Path) -> pathlib.Path:
    db = tmp_path / "thalamus_test.db"
    items = [
        MemoryItem(
            id=6101,
            brain="project",
            region="amygdala",
            title="Staging proxy requires X-Callosa-Trace header and port 9443",
            content=(
                "TRIGGER: Probing internal staging proxy /healthz. "
                "FAILURE: Port 8080 returns 403 Forbidden. "
                "FIX: Always probe port 9443 with header `X-Callosa-Trace: v2-strict` using `curl -sf`."
            ),
            trust_score=1.0,
            stage="graduated",
            tags=["staging", "proxy", "healthz", "curl", "port"],
        ),
        MemoryItem(
            id=6102,
            brain="project",
            region="basal_ganglia",
            title="TLS client cert rotation checklist",
            content="Rotate staging mTLS certs via Vault PKI and verify expiration > 72h.",
            trust_score=0.95,
            stage="graduated",
            tags=["staging", "tls", "cert"],
        ),
    ]
    init_sqlite_brain(str(db), items, [(6101, "fixes", 6102)])
    return db


def test_version_and_configs_round_trip() -> None:
    assert __version__ == "2.0.0"

    default_cfg = CallosaConfig.load(REPO_ROOT / "configs" / "default.toml")
    assert default_cfg.thalamus.mode == "off"
    assert default_cfg.thalamus.tier1_tau_inject == pytest.approx(0.45)
    assert default_cfg.thalamus.tier2_tau_inject == pytest.approx(0.35)
    assert default_cfg.thalamus.loop_min_clause == 5
    assert default_cfg.thalamus.tier2_literal_fallback is True

    nt_cfg = CallosaConfig.load(REPO_ROOT / "configs" / "neural_thalamus.toml")
    assert nt_cfg.thalamus.mode == "cascade"
    assert nt_cfg.proxy.inner_voice_format == "conversational"
    assert nt_cfg.proxy.inner_voice_prompt_mode == "universal_gated"
    assert nt_cfg.thalamus.tier1_tau_inject == pytest.approx(0.45)
    assert nt_cfg.thalamus.tier2_tau_inject == pytest.approx(0.35)
    assert nt_cfg.thalamus.tier2_timeout_ms == pytest.approx(1200.0)

    serialized = config_to_toml(nt_cfg)
    parsed = tomllib.loads(serialized)
    reloaded = CallosaConfig.model_validate(parsed)
    assert reloaded.proxy.inner_voice_prompt_mode == "universal_gated"
    assert reloaded.proxy.inner_voice_format == "conversational"
    assert reloaded.thalamus.mode == "cascade"
    assert reloaded.thalamus.tier1_tau_inject == pytest.approx(0.45)
    assert reloaded.thalamus.tier2_tau_inject == pytest.approx(0.35)
    assert reloaded.thalamus.loop_min_clause == 5
    assert reloaded.thalamus.tier2_literal_fallback is True


def test_universal_gated_formatting_and_no_self_trigger() -> None:
    hdr = get_inner_voice_header("universal_gated")
    assert "optional linked note" in hdr
    assert "DO NOT emit `[walk #ID]`" in hdr

    item = MemoryItem(
        id=6101,
        brain="project",
        region="amygdala",
        title="Staging proxy requires X-Callosa-Trace header and port 9443",
        content="TRIGGER: Probing /healthz. FIX: Probe port 9443 with X-Callosa-Trace: v2-strict.",
        trust_score=1.0,
        stage="graduated",
    )
    thought, cue = format_intuition_inner_voice(
        item,
        max_tokens=320,
        cue_mode="universal_gated",
        linked_hint=("linked fix", "TLS client cert rotation checklist"),
        conversational=True,
    )
    assert cue == ""
    assert '(optional linked note: "TLS client cert rotation checklist" — emit [walk #6101] only if relevant).' in thought
    assert "[walk #" not in _strip_injected_memory_blocks(thought)
    assert _detect_newly_completed_verb(thought, "#6101] only if relevant).") is None

    distilled = format_distilled_inner_voice(
        "I should probe port 9443 with X-Callosa-Trace: v2-strict instead of 8080",
        item_id=6101,
        linked_hint=("linked fix", "TLS client cert rotation checklist"),
        cue_mode="universal_gated",
    )
    assert distilled.startswith("I should probe port 9443 with X-Callosa-Trace: v2-strict instead of 8080.")
    assert '(optional linked note: "TLS client cert rotation checklist" — emit [walk #6101] only if relevant).' in distilled
    assert "[walk #" not in _strip_injected_memory_blocks(distilled)
    assert _detect_newly_completed_verb(distilled, "#6101] only if relevant).") is None


class _RecordingBackend:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_shared_coordinator_does_not_close_shared_backends() -> None:
    t1 = _RecordingBackend()
    t2 = _RecordingBackend()
    coord = NeuralThalamusCoordinator(
        ThalamusConfig(mode="cascade"),
        tier1=t1,  # type: ignore[arg-type]
        tier2=t2,  # type: ignore[arg-type]
        owns_backends=False,
    )
    coord.close()
    assert not t1.closed
    assert not t2.closed


class _FakeCoordinator:
    def __init__(self, mode: str, decisions: list[ThalamusDecision]) -> None:
        self.config = ThalamusConfig(mode=mode)  # type: ignore[arg-type]
        self._decisions = list(decisions)
        self.calls: list[dict[str, Any]] = []
        self.reset_count = 0

    def reset_turn(self) -> None:
        self.reset_count += 1

    def close(self) -> None:
        pass

    async def evaluate_async(
        self,
        *,
        task_goal: str,
        clause: str,
        candidates: list[ThalamusCandidateInput],
        heuristic_fire: bool,
        heuristic_reason: str,
        heuristic_winner: ThalamusCandidateInput | None,
        clause_index: int | None = None,
    ) -> ThalamusDecision:
        self.calls.append(
            {
                "task_goal": task_goal,
                "clause": clause,
                "heuristic_fire": heuristic_fire,
                "heuristic_reason": heuristic_reason,
                "clause_index": clause_index,
                "n_cands": len(candidates),
            }
        )
        d = self._decisions.pop(0)
        if d.winner is None and d.fire and candidates:
            d.winner = candidates[0]
        return d


def _start_mock_sse_server(segments: list[list[dict[str, Any]]]):
    state = {"idx": 0, "bodies": []}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            state["bodies"].append(body)
            seg_deltas = segments[min(state["idx"], len(segments) - 1)]
            state["idx"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for idx, d in enumerate(seg_deltas):
                chunk = {
                    "id": f"cmpl-t-{state['idx']}",
                    "created": 1,
                    "model": "mock",
                    "choices": [
                        {
                            "index": 0,
                            "delta": d,
                            "finish_reason": "stop" if idx == len(seg_deltas) - 1 else None,
                        }
                    ],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, state, f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"


def _run_proxy_stream(
    tmp_path: pathlib.Path,
    db_path: pathlib.Path,
    endpoint: str,
    cfg: CallosaConfig,
    coord: _FakeCoordinator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    proxy = OpenAICognitiveProxy(
        config=cfg,
        mounted_brains=["project"],
        arm=3,
        upstream_base_url=endpoint,
        db_paths=[str(db_path)],
        traces_dir=tmp_path / "traces",
        on_event=events.append,
        thalamus=coord,  # type: ignore[arg-type]
    )

    async def _collect():
        out = []
        body = {
            "model": "mock",
            "messages": [{"role": "user", "content": "Check staging proxy /healthz endpoint."}],
            "stream": True,
        }
        async for ch in proxy.stream_chat_completion(body, profile="test"):
            out.append(ch)
        return out

    chunks = asyncio.run(_collect())
    return chunks, events


def test_proxy_thalamus_shadow_tier1_and_cascade_modes(tmp_path: pathlib.Path) -> None:
    reset_session_dedup_cache()
    db = _make_sample_db(tmp_path)
    reasoning_clause = (
        "Let me inspect the staging proxy /healthz curl command and verify the exact port and header required. "
    )

    def _base_cfg(mode: str) -> CallosaConfig:
        cfg = CallosaConfig()
        cfg.locira.backend = "sqlite"
        cfg.locira.project_db_path = str(db)
        cfg.locira.default_layers = ["project"]
        cfg.monitor.min_clause_tokens = 6
        cfg.gate.cooldown_tokens = 0
        cfg.gate.thresholds["tau_amyg"] = 0.25
        cfg.proxy.injection_style = "inner_voice"
        cfg.proxy.inner_voice_format = "conversational"
        cfg.proxy.inner_voice_prompt_mode = "universal_gated"
        cfg.proxy.echo_inner_voice_downstream = False
        cfg.thalamus.mode = mode  # type: ignore[assignment]
        return cfg

    # 1) shadow: adds thalamus_* telemetry, never suppresses heuristic fire
    srv, th, state, url = _start_mock_sse_server([
        [{"reasoning_content": reasoning_clause}],
        [{"content": "done"}],
    ])
    try:
        cand_dummy = ThalamusCandidateInput(6101, "project", "amygdala", "t", "c", 0.9)
        fake_score = ThalamusScore(cand_dummy, (0.9, 0.05, 0.05), 0, 0.02, False, 11.0)
        coord = _FakeCoordinator("shadow", [
            ThalamusDecision(mode="shadow", fire=True, reason="fired", top_score=fake_score, total_latency_ms=11.0)
        ])
        _, events = _run_proxy_stream(tmp_path, db, url, _base_cfg("shadow"), coord)
        scans = [e for e in events if e["type"] == "subconscious_scan"]
        ints = [e for e in events if e["type"] == "intuition"]
        assert scans and scans[0]["thalamus_action"] == "SKIP_IRRELEVANT"
        assert coord.calls[0]["clause_index"] == 1
        assert len(ints) == 1
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=2)

    # 2) tier1: suppresses heuristic false positive
    reset_session_dedup_cache()
    srv, th, state, url = _start_mock_sse_server([
        [{"reasoning_content": reasoning_clause}, {"content": "done"}],
    ])
    try:
        coord = _FakeCoordinator("tier1", [
            ThalamusDecision(mode="tier1", fire=False, reason="tier1_skip_skip_irrelevant", total_latency_ms=12.0)
        ])
        _, events = _run_proxy_stream(tmp_path, db, url, _base_cfg("tier1"), coord)
        assert not [e for e in events if e["type"] == "intuition"]
        assert [e for e in events if e["type"] == "subconscious_scan"][0]["thalamus_fire"] is False
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=2)

    # 3) cascade distilled whisper preserves linked [walk #ID] suffix
    reset_session_dedup_cache()
    srv, th, state, url = _start_mock_sse_server([
        [{"reasoning_content": reasoning_clause}],
        [{"content": "done"}],
    ])
    try:
        coord = _FakeCoordinator("cascade", [
            ThalamusDecision(
                mode="cascade",
                fire=True,
                reason="cascade_inject",
                distilled_whisper="I should probe port 9443 with X-Callosa-Trace: v2-strict.",
                tier2_decision="INJECT",
                total_latency_ms=140.0,
            )
        ])
        _, events = _run_proxy_stream(tmp_path, db, url, _base_cfg("cascade"), coord)
        resumed_reasoning = state["bodies"][1]["messages"][-1]["reasoning_content"]
        assert "I should probe port 9443 with X-Callosa-Trace: v2-strict." in resumed_reasoning
        assert 'optional linked note: "TLS client cert rotation checklist" — emit [walk #6101] only if relevant' in resumed_reasoning
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=2)

    # 4) cascade WRAP_UP injects nudge without recording a fake delivered memory
    reset_session_dedup_cache()
    srv, th, state, url = _start_mock_sse_server([
        [{"reasoning_content": reasoning_clause}],
        [{"content": "done"}],
    ])
    try:
        coord = _FakeCoordinator("cascade", [
            ThalamusDecision(
                mode="cascade",
                fire=True,
                reason="cascade_wrap_up",
                wrap_up_nudge="I have enough context; let me run curl and verify.",
                tier2_decision="WRAP_UP",
                total_latency_ms=120.0,
            )
        ])
        _, events = _run_proxy_stream(tmp_path, db, url, _base_cfg("cascade"), coord)
        ints = [e for e in events if e["type"] == "intuition"]
        assert len(ints) == 1 and ints[0]["kind"] == "wrap_up"
        assert "memory_id" not in ints[0]
        resumed_reasoning = state["bodies"][1]["messages"][-1]["reasoning_content"]
        assert "I have enough context; let me run curl and verify." in resumed_reasoning
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=2)
