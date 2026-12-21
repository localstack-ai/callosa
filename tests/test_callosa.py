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


def test_agent_tool_names_filtered_from_anchors_and_clause_queries() -> None:
    from callosa.config import MonitorConfig
    from callosa.locira_bridge import LociraBridge
    from callosa.monitor import SubconsciousMonitor
    from callosa.working_memory import WorkingMemory, extract_entities
    from callosa.config import LociraConfig

    anchors = extract_entities("Use write_file and read_file via terminal for django_query_bug", limit=6)
    low = [a.lower() for a in anchors]
    assert "write_file" not in low
    assert "read_file" not in low
    assert "terminal" not in low
    assert "django_query_bug" in low

    wm = WorkingMemory.from_prompt("Fix django_query_bug in models.py")
    mon = SubconsciousMonitor(MonitorConfig(), LociraBridge(LociraConfig()))
    q = mon.build_grounded_query("Call write_file and read_file to update models.py now.", wm)
    assert "write_file" not in q.lower()
    assert "read_file" not in q.lower()
    assert "django_query_bug" in q


def test_gate_can_fire_now_short_circuits_budget_and_cooldown() -> None:
    from callosa.config import GateConfig
    from callosa.gate import MetacognitiveGate

    cfg = GateConfig(cooldown_tokens=128, max_subconscious_interrupts=2)
    gate = MetacognitiveGate(cfg)
    assert gate.can_fire_now(0) == (True, "ok")

    gate.last_interrupt_token = 100
    assert gate.can_fire_now(150) == (False, "cooldown")
    assert gate.can_fire_now(228) == (True, "ok")

    gate.turn_interrupt_count = 2
    assert gate.can_fire_now(500) == (False, "budget")

    # Session interrupt cap persists across normal turn resets and clears only on new session
    cfg_sess = GateConfig(cooldown_tokens=0, max_subconscious_interrupts=4, max_session_interrupts=2)
    sgate = MetacognitiveGate(cfg_sess)
    sgate.session_interrupt_count = 2
    assert sgate.can_fire_now(500) == (False, "session_budget")
    sgate.reset_turn(clear_session_dedup=False)
    assert sgate.can_fire_now(500) == (False, "session_budget")
    sgate.reset_turn(clear_session_dedup=True)
    assert sgate.can_fire_now(500) == (True, "ok")


def test_stream_conditioning_header_has_no_intuition_template() -> None:
    from callosa.prompts import STREAM_CONDITIONING_HEADER

    assert '<intuition id="412"' not in STREAM_CONDITIONING_HEADER
    assert "NEVER generate, copy, or format `<intuition" in STREAM_CONDITIONING_HEADER


def test_format_intuition_block_omits_brain_tag() -> None:
    from callosa.models import MemoryItem
    from callosa.verbs import format_intuition_block

    item = MemoryItem(
        id=1182,
        region="amygdala",
        title="Very long warning title",
        content="Long explanation " * 80,
        trust_score=0.95,
    )
    rendered = format_intuition_block(item, max_tokens=120)
    assert "[... truncated; memory #1182 has additional detail]" in rendered
    assert "<brain" not in rendered.lower()


def test_strip_xml_memory_blocks_prevents_false_verb_match() -> None:
    from callosa.proxy import _BRAIN_TAG_COMPLETE_RE, _strip_xml_memory_blocks

    raw = (
        'Analyzing issue. <intuition id="1182">Example <brain op="walk" id="1182" /> inside note</intuition>\n'
        '<mem op="walk">See <brain op="recall" query="x" /></mem>\n'
        '<intuition id="1183">Unclosed <brain op="walk" id="1183" />'
    )
    cleaned = _strip_xml_memory_blocks(raw)
    assert _BRAIN_TAG_COMPLETE_RE.search(cleaned) is None

    real_call = cleaned + ' Now checking <brain op="recall" query="sphinx" />'
    m = _BRAIN_TAG_COMPLETE_RE.search(_strip_xml_memory_blocks(real_call))
    assert m is not None
    assert "sphinx" in m.group(0)


def test_gate_filters_interrogative_curiosity_meta_items() -> None:
    from callosa.config import GateConfig
    from callosa.gate import MetacognitiveGate, _is_interrogative_meta_item
    from callosa.models import Candidate, MemoryItem
    from callosa.working_memory import WorkingMemory

    gate = MetacognitiveGate(GateConfig(cooldown_tokens=0, thresholds={"tau_amyg": 0.5}))
    wm = WorkingMemory.from_prompt("debug query", mounted_brains=["permanent"])

    bad_titles = [
        "Why do inverted-condition bugs (items 362, 447) cluster so heavily in delegation patterns",
        "Does mypy's possibly-undefined error code have a planned promotion to strict",
        "Can a single static analysis rule catch all three categories",
        "Should this helper validate input?",
        "Has the Möbius function of a partition lattice ever been empirically cal",
        "Did the compiler emit a relocation error on arm64",
        "Was this regression introduced in the v2 scheduler",
        "Were all open handles closed before fork",
        "Have any benchmarks confirmed the latency drop",
        "Have the worker buffers been flushed prior to shutdown",
    ]
    for idx, title in enumerate(bad_titles, 1):
        it = MemoryItem(id=idx, brain="permanent", region="amygdala", title=title, content="meta question", trust_score=1.0)
        assert _is_interrogative_meta_item(it) is True
        scored = gate.score_candidate(Candidate(item=it, similarity=0.95), wm)
        assert scored.normalized_ratio == 0.0

    good_titles = [
        "Do not call __dict__ as a function",
        "When widespread test failures appear after a validator change, inspect the allowlist first",
        "is not None vs is None inverts conditional fallback logic",
        "Have the worker flush buffers before exiting",
        "Has no effect when strict mode is disabled",
    ]
    for idx, title in enumerate(good_titles, 100):
        it = MemoryItem(id=idx, brain="permanent", region="amygdala", title=title, content="concrete rule", trust_score=1.0)
        assert _is_interrogative_meta_item(it) is False
        scored = gate.score_candidate(Candidate(item=it, similarity=0.95), wm)
        assert scored.normalized_ratio > 1.0


def test_bracket_verb_parsing_and_placeholder_rejection() -> None:
    from callosa.verbs import INLINE_VERB_RE, parse_verb_tag

    assert parse_verb_tag("let me check [walk #8271]") is not None
    v1 = parse_verb_tag("let me check [walk #8271]")
    assert v1 is not None and v1.op == "walk" and v1.attrs == {"id": "8271"}

    v2 = parse_verb_tag("also [walk 412 hops=1]")
    assert v2 is not None and v2.op == "walk" and v2.attrs == {"id": "412", "hops": "1"}

    v3 = parse_verb_tag('searching [recall "AES-256 R6 decryption"]')
    assert v3 is not None and v3.op == "recall" and v3.attrs == {"query": "AES-256 R6 decryption"}

    v4 = parse_verb_tag("history [lineage #415]")
    assert v4 is not None and v4.op == "lineage" and v4.attrs == {"id": "415"}

    # Placeholders must NEVER match
    for bad in ('[walk #ID]', '[recall "query"]', '[recall "topic"]', '[recall "..."]', '[recall "a"]'):
        assert parse_verb_tag(bad) is None
        if bad == '[walk #ID]':
            assert INLINE_VERB_RE.search(bad) is None


def test_inner_voice_formatters_zero_xml_and_self_trigger_safe() -> None:
    from callosa.models import MemoryItem
    from callosa.proxy import _strip_injected_memory_blocks
    from callosa.verbs import INLINE_VERB_RE, format_intuition_inner_voice, format_mem_inner_voice

    short_item = MemoryItem(id=11136, region="amygdala", title="Missing flush", content="Call f.flush() before subprocess read.")
    thought, cue = format_intuition_inner_voice(short_item, max_tokens=140)
    assert "(#11136):" in thought
    assert "[walk #" not in thought
    assert "<intuition" not in thought and "<mem" not in thought and "<brain" not in thought
    assert cue == ""
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(thought)) is None

    long_item = MemoryItem(
        id=8271,
        region="amygdala",
        title="AES-256 R6 traps",
        content=("KEY is E[:16] and IV is E[16:32]. " * 40).strip(),
    )
    t_long, _ = format_intuition_inner_voice(long_item, max_tokens=80)
    assert "... (truncated; full note & linked memories via [walk #8271])." in t_long
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(t_long)) is None

    mem_txt, mem_cue = format_mem_inner_voice("walk", [long_item, short_item], note="walk from #8271 (2 hops)", max_tokens=360)
    assert mem_txt.startswith("(Recalling from memory — walk from #8271 (2 hops):")
    assert "#8271 [amygdala]:" in mem_txt
    assert "#11136 [amygdala]:" in mem_txt
    assert "<mem" not in mem_txt and "</mem>" not in mem_txt
    assert mem_cue == ""
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(mem_txt)) is None

    # Mid-stream echoed hint BEFORE closing ')' arrives must ALSO be stripped
    partial_echo = "23 more memories hidden... (truncated; full note & linked memories via [walk #6339]"
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(partial_echo)) is None
    # Backtick-quoted meta-mentions must NOT trigger walks, while unquoted [walk #id] MUST trigger
    backtick_meta = "The walk syntax `[walk #1361]` is emitted inside thinking."
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(backtick_meta)) is None
    real_walk = "That is directly relevant. [walk #6339]"
    assert INLINE_VERB_RE.search(_strip_injected_memory_blocks(real_walk)) is not None
