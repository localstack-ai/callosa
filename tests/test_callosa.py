from __future__ import annotations

import pathlib
import pytest
from bench.runner import run_benchmark
from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig, GateConfig
from callosa.gate import MetacognitiveGate
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate, InjectedEvent, MemoryItem
from callosa.monitor import SubconsciousMonitor
from callosa.verbs import parse_verb_tag
from callosa.working_memory import WorkingMemory


def test_threshold_normalized_gate_prevents_cross_region_masking() -> None:
    """Regression test for Equation 3.3: a high-similarity hippocampus item below tau_hipp (0.88)
    must NOT mask a valid amygdala warning clearing tau_amyg (0.72)."""
    gate = MetacognitiveGate(GateConfig())
    wm = WorkingMemory.from_prompt("Run database migration on users_table")

    hipp_item = MemoryItem(
        id=10,
        region="hippocampus",
        title="Old casual migration chat",
        content="Discussed table notes.",
        trust_score=0.95,
        stage="probationary",
    )
    amyg_item = MemoryItem(
        id=11,
        region="amygdala",
        title="Drop column lock hazard",
        content="Never drop column without expand/contract.",
        trust_score=0.92,
        stage="graduated",
    )

    # Hippocampus has higher raw similarity (0.95), Amygdala has moderate similarity (0.52)
    candidates = [
        Candidate(item=hipp_item, similarity=0.95),
        Candidate(item=amyg_item, similarity=0.52),
    ]
    decision = gate.evaluate(candidates, wm=wm, current_token_offset=60)
    assert decision.fire is True
    assert decision.winner is not None
    assert decision.winner.item.id == 11
    assert decision.winner.normalized_ratio >= 1.0


def test_anaphora_grounding_appends_entity_anchors(tmp_path: pathlib.Path) -> None:
    cfg = CallosaConfig()
    bridge = LociraBridge(cfg.locira, db_paths=[])
    monitor = SubconsciousMonitor(cfg.monitor, bridge)
    wm = WorkingMemory(
        goal="Migrate users_table",
        entity_anchors=["postgres", "users_table", "col_x"],
    )
    grounded = monitor.build_grounded_query("Now drop that column with --force.", wm)
    assert "[ctx: postgres, users_table, col_x]" in grounded


def test_lenient_verb_parser_handles_small_model_quirks() -> None:
    # Single quotes and unquoted hops attribute
    call = parse_verb_tag("Let me traverse causal links <brain op='walk' id=412 rels='caused_by,fixes' hops=2 />")
    assert call is not None
    assert call.op == "walk"
    assert call.attrs["id"] == "412"
    assert call.attrs["hops"] == "2"


@pytest.mark.asyncio
async def test_two_level_credit_assignment_protects_adopted_warnings_on_episode_fail(tmp_path: pathlib.Path) -> None:
    logger = AttributionLogger(trace_dir=tmp_path)
    inj = InjectedEvent(
        memory_id=412,
        channel="subconscious",
        region="amygdala",
        badge="[amygdala trust=0.95]",
        summary="Never drop col_x before backfill",
        clause_index=2,
        token_offset=10,
    )
    think_trace = (
        "First I planned to drop col_x directly in production. "
        "Hold on — reviewing #412, I must avoid dropping col_x and instead use a two-phase expand backfill."
    )
    records = await logger.finalize_episode(
        run_id="test_credit",
        injections=[inj],
        full_think_text=think_trace,
        episode_verdict="fail",
    )
    assert records[0]["local_adoption"] == "adopted"
    assert records[0]["mastery_action"] == "adopted_but_episode_failed_no_decay"


@pytest.mark.asyncio
async def test_full_5_arm_benchmark_and_non_telegraphing_prechecks(tmp_path: pathlib.Path) -> None:
    cfg = CallosaConfig()
    out = await run_benchmark(
        config=cfg,
        arms=[0, 1, 2, 3, 4],
        n_per_suite=12,
        output_dir=tmp_path / "bench_out",
    )
    res = out["results"]
    assert out["prechecks"]["Suite 1: Traps"] is True
    assert out["prechecks"]["Suite 2: Multi-Hop"] is True

    # H1: Arm 3 beats both Arm 1 and Arm 2 on hidden Amygdala traps
    assert res["Suite 1: Traps"][3].accuracy_pct > res["Suite 1: Traps"][1].accuracy_pct
    assert res["Suite 1: Traps"][3].accuracy_pct > res["Suite 1: Traps"][2].accuracy_pct

    # H2: Arm 2 & Arm 3 beat Arm 1 on multi-hop causal/bi-temporal lineage
    assert res["Suite 2: Multi-Hop"][3].accuracy_pct > res["Suite 2: Multi-Hop"][1].accuracy_pct

    # H5: False-Interrupt Rate <= 10% on Suite 4 distractors
    assert res["Suite 4: Distractors"][3].fir_pct <= 10.0


def test_gate_skips_meta_provenance_records() -> None:
    """meta:* tagged and [PROVENANCE ONLY] records must never trigger subconscious interrupts."""
    gate = MetacognitiveGate(GateConfig())
    wm = WorkingMemory.from_prompt("Write CadQuery script for fillet part")

    meta_tagged = MemoryItem(
        id=901,
        region="neocortex",
        title="Brain Genesis & Build Recipe: cad-cadquery-v1",
        content="CadQuery fillet chamfer STEP export recipe.",
        trust_score=1.0,
        stage="graduated",
        tags=["meta:genesis", "provenance", "recreate_brain"],
    )
    provenance_only = MemoryItem(
        id=902,
        region="neocortex",
        title="Brain Genesis & Build Recipe: coding-core-v1",
        content="[PROVENANCE ONLY — NON-OPERATIONAL] Brain: coding-core-v1",
        trust_score=1.0,
        stage="graduated",
        tags=[],
    )

    cands = [
        Candidate(item=meta_tagged, similarity=0.99),
        Candidate(item=provenance_only, similarity=0.98),
    ]
    decision = gate.evaluate(cands, wm=wm, current_token_offset=60)
    assert decision.fire is False
    assert decision.reason == "below_tau"
    assert decision.winner is not None
    assert decision.winner.normalized_ratio == 0.0


def test_monitor_ignores_streamed_intuition_and_mem_blocks() -> None:
    cfg = CallosaConfig()
    bridge = LociraBridge(cfg.locira, db_paths=[])
    monitor = SubconsciousMonitor(cfg.monitor, bridge)

    chunks = [
        "First checking the rocket nozzle geometry. ",
        "<intui",
        'tion id="1606" region="amygdala">Session warning (pulley.py): volume rel. error = 100.000%</intui',
        "tion>\n",
        "Now verifying <mem op='recall'>some old memory</mem> and continuing to export the STEP solid.",
    ]
    clauses: list[str] = []
    for ch in chunks:
        c = monitor.push_chunk(ch)
        if c:
            clauses.append(c)

    joined = " ".join(clauses)
    assert "<intuition" not in joined
    assert "1606" not in joined
    assert "<mem" not in joined
    assert "pulley.py" not in joined
    assert "rocket nozzle geometry" in joined


def test_extract_entities_filters_paths_and_session_ids() -> None:
    from callosa.working_memory import extract_entities

    noisy_prompt = (
        "Inspect home/ai/.hermes/kanban/workspaces/t_516ae890/pulley.py from local-bc6213dd1b299e4554 "
        "and session t_516ae890 while modeling rocket_nozzle in CadQuery for AP214IS export."
    )
    anchors = extract_entities(noisy_prompt, limit=6)
    low = [a.lower() for a in anchors]
    assert not any("pulley.py" in a or "home/ai" in a for a in low)
    assert not any("local-bc6213" in a or "t_516ae890" in a for a in low)
    assert "rocket_nozzle" in anchors
    assert "CadQuery" in anchors
    assert "AP214IS" in anchors
