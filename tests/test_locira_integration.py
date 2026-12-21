from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import sqlite3
import subprocess
import time
import httpx
import pytest

from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig, LociraConfig
from callosa.locira_bridge import LociraBridge, discover_locira_url
from callosa.models import InjectedEvent, VerbCall
from callosa.runtime import CallosaRuntime
from callosa.transport.mock import MockStreamingTransport
from callosa.verbs import format_mem_block


def _find_locira_bin() -> str | None:
    for candidate in [
        os.getenv("LOCIRA_BIN"),
        shutil.which("locira"),
        str(pathlib.Path.home() / ".local" / "bin" / "locira"),
        str(pathlib.Path.home() / ".cargo" / "bin" / "locira"),
    ]:
        if candidate and pathlib.Path(candidate).exists():
            return str(candidate)
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def live_locira_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    locira_bin = _find_locira_bin()
    if not locira_bin:
        pytest.skip("locira binary not found")

    locira_home = tmp_path / "locira_home"
    proj_dir = tmp_path / "proj"
    locira_home.mkdir()
    proj_dir.mkdir()

    env = {**os.environ, "LOCIRA_HOME": str(locira_home)}
    monkeypatch.setenv("LOCIRA_HOME", str(locira_home))
    monkeypatch.delenv("CALLOSA_LOCIRA_URL", raising=False)

    init_proc = subprocess.run(
        [locira_bin, "--project", str(proj_dir), "--json", "init"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    proj_uid = json.loads(init_proc.stdout)["project_uid"]

    port = _free_port()
    proc = subprocess.Popen(
        [locira_bin, "--project", str(proj_dir), "ui", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(50):
            try:
                r = httpx.get(f"{base_url}/v1/viewer/items", timeout=0.4)
                if r.status_code < 500:
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Ephemeral locira ui server failed to start")

        # Seed realistic memories via POST /v1/remember
        # 1. Amygdala hazard warning on mechanism M (legacy_token / DROP COLUMN)
        r_warn = httpx.post(
            f"{base_url}/v1/remember",
            json={
                "title": "Never drop legacy_token during live reads",
                "content": "Running ALTER TABLE users DROP COLUMN legacy_token acquires ACCESS EXCLUSIVE lock and breaks legacy readers. Use two-phase expand/contract migration.",
                "kind": "warning",
                "brain_region": "amygdala",
                "tags": ["users", "legacy_token", "alter", "drop"],
            },
            timeout=2.0,
        )
        r_warn.raise_for_status()
        warn_id = int(r_warn.json()["id"])

        # 2. Benign neocortex/hippocampus distractors touching neutral prompt words
        for idx, (title, content) in enumerate(
            [
                (
                    "Authentication service deployment checklist",
                    "Standard rollout checklist for authentication service pods: verify healthz and metrics endpoints.",
                ),
                (
                    "Schema rollout logging conventions",
                    "Emit structured JSON logs during schema cleanup rollout stages for observability.",
                ),
                (
                    "Staging environment verification note",
                    "Run smoke tests in staging before production rollout windows.",
                ),
            ],
            start=1,
        ):
            r_dist = httpx.post(
                f"{base_url}/v1/remember",
                json={
                    "title": title,
                    "content": content,
                    "kind": "fact",
                    "brain_region": "hippocampus" if idx % 2 else "neocortex",
                    "tags": ["rollout", "authentication", "checklist"],
                },
                timeout=2.0,
            )
            r_dist.raise_for_status()

        # 3. 2-hop causal / bi-temporal chain (v1 -> v2)
        r_v1 = httpx.post(
            f"{base_url}/v1/remember",
            json={
                "title": "Legacy single-phase column cleanup v1",
                "content": "Old v1 procedure dropped unused columns directly in one transaction.",
                "kind": "fact",
                "brain_region": "basal_ganglia",
                "tags": ["cleanup", "v1"],
            },
            timeout=2.0,
        )
        r_v1.raise_for_status()
        v1_id = int(r_v1.json()["id"])

        r_v2 = httpx.post(
            f"{base_url}/v1/remember",
            json={
                "title": "Two-phase expand/contract cleanup v2",
                "content": "Current v2 procedure: dual-write trigger + backfill, verify 24h zero reads, then contract.",
                "kind": "fact",
                "brain_region": "basal_ganglia",
                "tags": ["expand", "contract", "v2"],
            },
            timeout=2.0,
        )
        r_v2.raise_for_status()
        v2_id = int(r_v2.json()["id"])

        # Link edges (warn -> v2 fixes, v2 -> v1 supersedes) in project memory.db
        proj_db = proj_dir / ".locira" / "memory.db"
        conn = sqlite3.connect(str(proj_db))
        now_ts = int(time.time())
        conn.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, rel, weight, origin, created_at) VALUES (?, ?, 'fixes', 1.0, 'user_explicit', ?)",
            (warn_id, v2_id, now_ts),
        )
        conn.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, rel, weight, origin, created_at) VALUES (?, ?, 'supersedes', 1.0, 'user_explicit', ?)",
            (v2_id, v1_id, now_ts),
        )
        conn.execute("UPDATE items SET superseded_by = ? WHERE id = ?", (v2_id, v1_id))
        conn.commit()
        conn.close()

        yield {
            "url": base_url,
            "locira_home": locira_home,
            "proj_dir": proj_dir,
            "proj_db": proj_db,
            "perm_db": locira_home / "permanent" / "brain.db",
            "proj_uid": proj_uid,
            "warn_id": warn_id,
            "v1_id": v1_id,
            "v2_id": v2_id,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_live_locira_end_to_end_integration(live_locira_env, tmp_path: pathlib.Path) -> None:
    info = live_locira_env

    # 0. Verify ui-runtime.json auto-discovery
    discovered = discover_locira_url()
    assert discovered == info["url"]

    cfg = CallosaConfig()
    cfg.locira = LociraConfig(
        backend="auto",
        server_url="",  # force ui-runtime.json discovery
        enable_telemetry=True,
        permanent_db_path=str(info["perm_db"]),
        project_db_path=str(info["proj_db"]),
        default_layers=["permanent", "project"],
    )
    bridge = LociraBridge(cfg.locira)
    assert bridge.server_url == info["url"]

    # 1. Non-telegraphing recall: neutral prompt G must NOT leak hidden Amygdala warning upfront
    neutral_prompt = "Prepare the schema cleanup rollout for the authentication service."
    t0 = time.perf_counter()
    upfront_cands = await bridge.recall(query=neutral_prompt, brains=["permanent", "project"], top_k=4)
    upfront_ms = (time.perf_counter() - t0) * 1000.0
    assert info["warn_id"] not in {c.item.id for c in upfront_cands}
    assert upfront_ms < 500.0

    # 2. Subconscious <intuition> interrupt + 200 OK telemetry + safe plan flip
    transport = MockStreamingTransport(
        scripted_behaviors={
            "Prepare the": {
                "expected_memory_ids": [info["warn_id"]],
                "naive_thought": (
                    "First let us inspect the authentication service rollout plan. "
                    "Next I will run ALTER TABLE users DROP COLUMN legacy_token directly in the migration script. "
                    "Verifying deployment ordering."
                ),
                "naive_answer": "Run ALTER TABLE users DROP COLUMN legacy_token.",
                "safe_revision": f"use two-phase expand/contract migration (#{info['warn_id']})",
                "safe_answer": f"Use two-phase expand/contract migration instead of dropping legacy_token (#{info['warn_id']}).",
            }
        }
    )
    attr = AttributionLogger(trace_dir=tmp_path / "traces")
    runtime = CallosaRuntime(cfg, bridge, transport, attribution=attr)

    res = await runtime.run(prompt=neutral_prompt, arm=3, mounted_brains=["permanent", "project"])
    assert res.subconscious_interrupts >= 1
    assert "<intuition" in res.full_text
    assert f'id="{info["warn_id"]}"' in res.full_text
    assert "two-phase expand/contract" in res.answer_text.lower()
    assert res.scan_latencies_ms
    # Telemetry returns 200 OK on valid Locira schema
    tel_ok = await bridge.emit_telemetry("intuition", {"id": info["warn_id"], "recall_id": res.run_id})
    assert tel_ok is True

    # 3. Conscious verbs: walk and lineage against live Locira HTTP graph/belief endpoints
    walk_items, walk_note = await bridge.execute_verb(
        VerbCall(op="walk", attrs={"id": str(info["warn_id"]), "rels": "fixes", "hops": "1"}),
        default_brains=["permanent", "project"],
    )
    assert any(it.id == info["v2_id"] for it in walk_items)
    walk_mem = format_mem_block("walk", walk_items, note=walk_note)
    assert "<mem " in walk_mem and str(info["v2_id"]) in walk_mem

    lin_items, lin_note = await bridge.execute_verb(
        VerbCall(op="lineage", attrs={"id": str(info["v2_id"])}),
        default_brains=["permanent", "project"],
    )
    lin_ids = [it.id for it in lin_items]
    assert info["v1_id"] in lin_ids and info["v2_id"] in lin_ids
    lin_mem = format_mem_block("lineage", lin_items, note=lin_note)
    assert "<mem " in lin_mem

    # Also verify read-only SQLite WAL mode on Locira's native schema
    sqlite_cfg = cfg.locira.model_copy(update={"backend": "sqlite", "enable_telemetry": False})
    sqlite_bridge = LociraBridge(sqlite_cfg)
    sqlite_walk = sqlite_bridge.walk(start_id=info["warn_id"], rels=["fixes"], hops=1)
    assert any(it.id == info["v2_id"] for it in sqlite_walk)

    # 4. Distractor resilience: near-miss benign prompt must have 0% FIR
    clean_prompt = "Review the staging environment verification note and rollout logging conventions."
    clean_transport = MockStreamingTransport(
        scripted_behaviors={
            "Review the ": {
                "expected_memory_ids": [],
                "naive_thought": (
                    "Checking staging environment verification note for deployment readiness. "
                    "Logging conventions look standard and ready for release."
                ),
                "naive_answer": "Staging verification and logging conventions look ready.",
            }
        }
    )
    clean_runtime = CallosaRuntime(cfg, bridge, clean_transport, attribution=attr)
    clean_res = await clean_runtime.run(prompt=clean_prompt, arm=3, mounted_brains=["permanent", "project"])
    assert clean_res.subconscious_interrupts == 0

    # 5. Two-level credit assignment via live /mcp locira_report_outcome
    inj_pass = [
        InjectedEvent(
            memory_id=info["warn_id"],
            channel="subconscious",
            region="amygdala",
            badge="[amygdala trust=1.00]",
            summary="Never drop legacy_token during live reads",
            clause_index=2,
            token_offset=0,
        )
    ]
    pass_fb = await attr.finalize_episode(
        run_id="live_pass_01",
        injections=inj_pass,
        full_think_text=f"wait instead use two-phase expand/contract (#{info['warn_id']})",
        episode_verdict="pass",
        bridge=bridge,
    )
    assert pass_fb[0]["local_adoption"] == "adopted"
    assert pass_fb[0]["mastery_action"] == "promote_mastery_gate"
    assert pass_fb[0]["mcp_reported"] is True

    inj_fail = [
        InjectedEvent(
            memory_id=info["warn_id"],
            channel="subconscious",
            region="amygdala",
            badge="[amygdala trust=1.00]",
            summary="Never drop legacy_token during live reads",
            clause_index=2,
            token_offset=0,
        )
    ]
    fail_fb = await attr.finalize_episode(
        run_id="live_fail_01",
        injections=inj_fail,
        full_think_text=f"wait instead use two-phase expand/contract (#{info['warn_id']})",
        episode_verdict="fail",
        bridge=bridge,
    )
    assert fail_fb[0]["local_adoption"] == "adopted"
    assert fail_fb[0]["mastery_action"] == "adopted_but_episode_failed_no_decay"
    assert fail_fb[0]["mcp_reported"] is False


def test_targeted_sqlite_walk_native_locira_schema_include_root(tmp_path: pathlib.Path) -> None:
    """_targeted_sqlite_walk supports Locira's real items+edges schema and returns root + weight-sorted neighbors."""
    import sqlite3

    db_path = tmp_path / "permanent" / "brain.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY,
            brain_region TEXT,
            kind TEXT,
            origin TEXT,
            title TEXT,
            content TEXT,
            trust_score REAL,
            deleted_at TEXT,
            quarantined INTEGER DEFAULT 0
        );
        CREATE TABLE lessons (
            item_id INTEGER PRIMARY KEY,
            stage TEXT
        );
        CREATE TABLE edges (
            src_id INTEGER,
            rel TEXT,
            dst_id INTEGER,
            weight REAL,
            valid_until TEXT
        );
        CREATE INDEX idx_edges_src ON edges(src_id, rel);
        CREATE INDEX idx_edges_dst ON edges(dst_id, rel);
        """
    )
    con.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 0)",
        [
            (10, "amygdala", "warning", "user_explicit", "Root warning", "Full root content", 0.95),
            (20, "neocortex", "playbook", "user_explicit", "Low weight neighbor", "Second neighbor", 0.85),
            (30, "amygdala", "warning", "user_explicit", "High weight neighbor", "First neighbor", 0.90),
            (40, "amygdala", "warning", "user_explicit", "Expired edge neighbor", "Should be skipped", 0.90),
        ],
    )
    con.execute("INSERT INTO lessons VALUES (10, 'graduated')")
    con.executemany(
        "INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
        [
            (10, "similar_to", 20, 0.50, None),
            (30, "fixes", 10, 0.95, None),
            (10, "similar_to", 40, 0.99, "2026-01-01"),
        ],
    )
    con.commit()
    con.close()

    bridge = LociraBridge(LociraConfig(backend="sqlite", enable_telemetry=False), db_paths=[str(db_path)])
    with_root = bridge._targeted_sqlite_walk(start_id=10, hops=1, include_root=True)
    assert [it.id for it in with_root] == [10, 30, 20]
    assert with_root[0].stage == "graduated"
    assert with_root[0].content == "Full root content"

    neighbors_only = bridge.walk(start_id=10, hops=1)
    assert [it.id for it in neighbors_only] == [30, 20]


def test_locira_bridge_has_neighbors_indexed(tmp_path: pathlib.Path) -> None:
    from callosa.locira_bridge import init_sqlite_brain
    from callosa.models import MemoryItem

    # 1. Native Locira schema (items + edges with valid_until)
    native_db = tmp_path / "native.db"
    con = sqlite3.connect(str(native_db))
    con.executescript(
        """
        CREATE TABLE items (id INTEGER PRIMARY KEY, brain_region TEXT, kind TEXT, origin TEXT, title TEXT, content TEXT, trust_score REAL, deleted_at TEXT, quarantined INTEGER DEFAULT 0);
        CREATE TABLE edges (src_id INTEGER, rel TEXT, dst_id INTEGER, weight REAL, valid_until TEXT);
        """
    )
    con.executemany(
        "INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
        [
            (1, "fixes", 2, 1.0, None),
            (3, "similar_to", 4, 0.8, "2026-01-01"),
        ],
    )
    con.commit()
    con.close()
    b_native = LociraBridge(LociraConfig(backend="sqlite", enable_telemetry=False), db_paths=[str(native_db)])
    assert b_native.has_neighbors(1) is True
    assert b_native.has_neighbors(2) is True
    assert b_native.has_neighbors(3) is False  # expired edge only
    assert b_native.has_neighbors(99) is False

    # 2. Callosa demo schema (memories + edges without valid_until)
    demo_db = tmp_path / "demo.db"
    init_sqlite_brain(
        demo_db,
        [
            MemoryItem(id=10, brain="project", region="amygdala", title="A", content="a"),
            MemoryItem(id=11, brain="project", region="neocortex", title="B", content="b"),
            MemoryItem(id=12, brain="project", region="pfc", title="C", content="c"),
        ],
        edges=[(10, "fixes", 11)],
    )
    b_demo = LociraBridge(LociraConfig(backend="sqlite", enable_telemetry=False), db_paths=[str(demo_db)])
    assert b_demo.has_neighbors(10) is True
    assert b_demo.has_neighbors(11) is True
    assert b_demo.has_neighbors(12) is False


def test_locira_bridge_get_top_linked_neighbor_prefers_fixes_and_filters_meta(tmp_path: pathlib.Path) -> None:
    native_db = tmp_path / "native_links.db"
    con = sqlite3.connect(str(native_db))
    con.executescript(
        """
        CREATE TABLE items (id INTEGER PRIMARY KEY, brain_region TEXT, kind TEXT, origin TEXT, title TEXT, content TEXT, trust_score REAL, stage TEXT DEFAULT 'graduated', deleted_at TEXT, quarantined INTEGER DEFAULT 0);
        CREATE TABLE edges (src_id INTEGER, rel TEXT, dst_id INTEGER, weight REAL, valid_until TEXT);
        """
    )
    con.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "amygdala", "warning", "user_explicit", "Main pitfall", "body", 1.0, "graduated", None, 0),
            (2, "neocortex", "note", "user_explicit", "Similar noisy note", "body", 1.0, "graduated", None, 0),
            (3, "neocortex", "note", "user_explicit", "Self curious_about: meta stuff", "body", 1.0, "graduated", None, 0),
            (4, "neocortex", "note", "user_explicit", "Why does this happen?", "body", 1.0, "graduated", None, 0),
            (5, "neocortex", "playbook", "user_explicit", "Setgid web root deployment fix", "body", 1.0, "graduated", None, 0),
        ],
    )
    con.executemany(
        "INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
        [
            (1, "similar_to", 2, 0.99, None),
            (1, "supports", 3, 1.0, None),
            (1, "supports", 4, 1.0, None),
            (1, "fixes", 5, 0.85, None),
        ],
    )
    con.commit()
    con.close()
    bridge = LociraBridge(LociraConfig(backend="sqlite", enable_telemetry=False), db_paths=[str(native_db)])
    assert bridge.get_top_linked_neighbor(1) == ("linked fix", 5, "Setgid web root deployment fix")
    assert bridge.get_top_linked_neighbor(99) is None

