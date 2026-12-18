from __future__ import annotations

import json
import pathlib
import threading
import tomllib
from unittest.mock import patch

import httpx
import pytest

from callosa.config import CallosaConfig, GateConfig, LociraConfig
from callosa.gate import MetacognitiveGate
from callosa.gui_server import create_gui_server
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate, MemoryItem
from callosa.working_memory import WorkingMemory


@pytest.fixture()
def gui_server_url(tmp_path: pathlib.Path):
    # Copy default config into isolated workspace root so tests never touch repo configs/traces
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    default_src = pathlib.Path(__file__).resolve().parent.parent / "configs" / "default.toml"
    (cfg_dir / "default.toml").write_text(default_src.read_text(encoding="utf-8"), encoding="utf-8")

    server = create_gui_server(
        host="127.0.0.1",
        port=0,
        default_config="configs/default.toml",
        workspace_root=tmp_path,
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", tmp_path
    finally:
        server.shutdown()
        server.server_close()


def test_gui_static_and_security(gui_server_url) -> None:
    base_url, _ = gui_server_url
    r_index = httpx.get(f"{base_url}/", timeout=3.0)
    assert r_index.status_code == 200
    assert "Callosa Studio" in r_index.text

    r_css = httpx.get(f"{base_url}/static/styles.css", timeout=3.0)
    assert r_css.status_code == 200
    assert "--lobe-amygdala" in r_css.text

    r_js = httpx.get(f"{base_url}/static/app.js", timeout=3.0)
    assert r_js.status_code == 200
    assert "/api/run/stream" in r_js.text

    r_trav = httpx.get(f"{base_url}/static/../../pyproject.toml", timeout=3.0)
    assert r_trav.status_code in {403, 404}


def test_gui_config_demo_brain_and_recall(gui_server_url) -> None:
    base_url, tmp_path = gui_server_url

    r_status = httpx.get(f"{base_url}/api/status", timeout=5.0)
    assert r_status.status_code == 200
    st = r_status.json()
    assert "profiles" in st
    assert "default" in st["profiles"]

    r_cfg = httpx.get(f"{base_url}/api/config?profile=default", timeout=3.0)
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()["config"]
    assert cfg["gate"]["conflict_boost"] == pytest.approx(1.25)

    # Reject invalid profile name
    r_bad = httpx.post(
        f"{base_url}/api/config/save",
        json={"profile_name": "../evil", "config": cfg},
        timeout=3.0,
    )
    assert r_bad.status_code == 400

    # Save valid custom profile cleanly without api_key
    cfg["gate"]["cooldown_tokens"] = 64
    r_save = httpx.post(
        f"{base_url}/api/config/save",
        json={"profile_name": "custom_test", "config": cfg},
        timeout=3.0,
    )
    assert r_save.status_code == 200
    saved_toml = tmp_path / "configs" / "custom_test.toml"
    assert saved_toml.exists()
    parsed = tomllib.loads(saved_toml.read_text(encoding="utf-8"))
    assert parsed["gate"]["cooldown_tokens"] == 64
    assert "api_key" not in saved_toml.read_text(encoding="utf-8").lower()

    # Initialize demo brain & test recall
    r_init = httpx.post(
        f"{base_url}/api/demo-brain/init",
        json={"db_path": "./.locira/demo_memory.db"},
        timeout=3.0,
    )
    assert r_init.status_code == 200
    assert (tmp_path / ".locira" / "demo_memory.db").exists()

    r_brains = httpx.get(
        f"{base_url}/api/brains?backend=sqlite&project_db=./.locira/demo_memory.db",
        timeout=3.0,
    )
    assert r_brains.status_code == 200
    brain_ids = {b["id"] for b in r_brains.json()["brains"]}
    assert {"permanent", "project"}.issubset(brain_ids)

    r_rec = httpx.post(
        f"{base_url}/api/recall-test",
        json={
            "query": "ALTER TABLE users DROP COLUMN legacy_token",
            "brains": ["permanent", "project"],
            "locira": {"backend": "sqlite", "project_db_path": "./.locira/demo_memory.db"},
        },
        timeout=3.0,
    )
    assert r_rec.status_code == 200
    hits = r_rec.json()["results"]
    assert any(h["id"] == 412 for h in hits)


def test_gui_run_stream_sse_and_traces(gui_server_url) -> None:
    base_url, _ = gui_server_url
    cfg = CallosaConfig().model_dump()
    cfg["transport"]["mode"] = "mock"
    cfg["locira"]["backend"] = "sqlite"
    cfg["locira"]["project_db_path"] = "./.locira/demo_memory.db"

    events: list[dict] = []
    with httpx.stream(
        "POST",
        f"{base_url}/api/run/stream",
        json={
            "prompt": "Migrate the users table with zero downtime.",
            "arm": 3,
            "mounted_brains": ["permanent", "project"],
            "config": cfg,
            "session_id": "test_sess",
            "reset_session": True,
        },
        timeout=10.0,
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))

    types = [e["type"] for e in events]
    assert "run_start" in types
    assert "token" in types
    assert "subconscious_scan" in types
    assert "intuition" in types
    assert "working_memory" in types
    assert "run_complete" in types

    intuitions = [e for e in events if e["type"] == "intuition"]
    assert any(e["memory_id"] == 412 and e["region"] == "amygdala" for e in intuitions)

    complete = next(e for e in events if e["type"] == "run_complete")
    run_id = complete["run_id"]
    assert "expand/contract" in complete["answer_text"].lower()

    # Trace listing and detail endpoint
    r_traces = httpx.get(f"{base_url}/api/traces", timeout=3.0)
    assert r_traces.status_code == 200
    assert any(t["run_id"] == run_id for t in r_traces.json()["traces"])

    r_detail = httpx.get(f"{base_url}/api/traces/{run_id}", timeout=3.0)
    assert r_detail.status_code == 200
    assert len(r_detail.json()["events"]) >= 1


def test_gate_cross_brain_id_non_collision() -> None:
    gate = MetacognitiveGate(GateConfig())
    wm = WorkingMemory.from_prompt("Check CadQuery fillet and Python pytest", mounted_brains=["coding-core-v1", "cad-cadquery-v1"])

    gate.mark_delivered("coding-core-v1", 42, "Pytest fixture teardown")

    # Same numeric ID 42 in a different isolated brain must NOT be suppressed as already delivered
    cad_item = MemoryItem(
        id=42,
        brain="cad-cadquery-v1",
        region="amygdala",
        title="Avoid zero-thickness fillet failure in OCCT",
        content="Apply fillet after boolean cut and keep radius below edge thickness.",
        trust_score=0.95,
        stage="graduated",
    )
    decision = gate.evaluate([Candidate(item=cad_item, similarity=0.85)], wm=wm, current_token_offset=80)
    assert decision.fire is True
    assert decision.winner is not None
    assert decision.winner.item.brain == "cad-cadquery-v1"
    assert decision.winner.item.id == 42


@pytest.mark.asyncio
async def test_multibrain_http_recall_fanout_and_dedup() -> None:
    bridge = LociraBridge(LociraConfig(backend="http", server_url="http://127.0.0.1:8777", enable_telemetry=False), db_paths=[])
    observed_calls: list[tuple[str | None, str | None]] = []

    async def fake_post(url: str, params=None, headers=None, json=None):
        brain_param = (params or {}).get("brain")
        brain_header = (headers or {}).get("X-Locira-Brain")
        observed_calls.append((brain_param, brain_header))
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={
                "brief_id": f"brief-{brain_param}",
                "warnings": [
                    {
                        "id": 7,  # identical numeric ID across two isolated brains
                        "brain_region": "amygdala",
                        "title": f"Warning from {brain_param}",
                        "content": f"Specific constraint in {brain_param}",
                        "score": 0.9 if brain_param == "cad-cadquery-v1" else 0.7,
                    }
                ],
            },
        )

    client = bridge._get_http_client()
    with patch.object(client, "post", side_effect=fake_post):
        cands = await bridge._http_recall(
            query="fillet constraint",
            brains=["coding-core-v1", "cad-cadquery-v1"],
            top_k=4,
        )
    await bridge.aclose()

    assert ("coding-core-v1", "coding-core-v1") in observed_calls
    assert ("cad-cadquery-v1", "cad-cadquery-v1") in observed_calls
    assert len(cands) == 2
    assert {c.item.brain for c in cands} == {"coding-core-v1", "cad-cadquery-v1"}
    assert cands[0].item.brain == "cad-cadquery-v1"
