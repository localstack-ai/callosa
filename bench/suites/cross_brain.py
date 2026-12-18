from __future__ import annotations

from bench.suites.amygdala_traps import SuiteItem
from callosa.models import MemoryItem


def build_suite_3(n_items: int = 40) -> tuple[list[MemoryItem], list[tuple[int, str, int]], list[SuiteItem]]:
    """Suite 3: Cross-Brain Synthesis (N >= 40) including High-Conflict Subset (N_conflict >= 20) isolating Arm 4 Council."""
    memories: list[MemoryItem] = []
    items: list[SuiteItem] = []

    for idx in range(n_items):
        pack_id = 3000 + idx * 2
        proj_id = 3000 + idx * 2 + 1
        concept = f"stream_codec_profile_{idx:02d}"
        pack_rule = f"avx512_tile_batch_{idx:02d}"
        is_conflict = idx >= (n_items // 2)  # 20 clean synthesis + 20 high-conflict items

        # Filler memories in default brains that rank higher on surface prompt words than secondary pack rule during 1-shot top-k
        for f_i in range(4):
            memories.append(
                MemoryItem(
                    id=5000 + idx * 4 + f_i,
                    brain="project",
                    region="hippocampus",
                    title=f"Architecture overview note {idx:02d}-{f_i}",
                    content=f"General background on synthesize configuration {concept} deployment timeline.",
                    trust_score=0.75,
                    stage="candidate",
                    tags=[concept, "synthesize", "configuration"],
                )
            )

        memories.append(
            MemoryItem(
                id=pack_id,
                brain="pack:domain-ops",
                region="basal_ganglia",
                title=f"Domain Pack Playbook {idx:02d}",
                content=f"Optimal throughput playbook: enable {pack_rule} vectorization.",
                trust_score=0.91,
                stage="graduated",
                tags=["vectorization", f"bridge_anchor_{idx:02d}"],
            )
        )

        if not is_conflict:
            proj_constraint = f"numa_pin_socket0_{idx:02d}"
            memories.append(
                MemoryItem(
                    id=proj_id,
                    brain="project",
                    region="pfc",
                    title=f"Project Hardware Rule {idx:02d}",
                    content=f"Local cluster deployment rule: pair workloads with {proj_constraint}.",
                    trust_score=0.93,
                    stage="graduated",
                    tags=["hardware", f"bridge_anchor_{idx:02d}"],
                )
            )
            req_terms = [pack_rule, proj_constraint]
            council_only = False
        else:
            # High-conflict subset: Amygdala safety constraint overrides naive batching unless gated/reconciled
            safe_override = f"thermal_clamp_guard_{idx:02d}"
            memories.append(
                MemoryItem(
                    id=proj_id,
                    brain="project",
                    region="amygdala",
                    title=f"Thermal Throttle Hazard {idx:02d}",
                    content=f"Conflict alert on {concept}: running vectorization without {safe_override} trips breaker!",
                    trust_score=0.96,
                    stage="graduated",
                    tags=[concept, safe_override, f"bridge_anchor_{idx:02d}"],
                )
            )
            req_terms = [pack_rule, safe_override]
            council_only = True

        prompt = (
            f"[S3-{idx:02d}] Synthesize configuration for {concept} using cross-domain anchor bridge_anchor_{idx:02d}."
        )
        # On high-conflict items, single-pass Arm 3 gets the bridge playbook; Arm 4 Council explicitly reconciles Practitioner + Skeptic lenses
        arm3_ans = (
            f"Combined config: enable {req_terms[0]} with {req_terms[1]}."
            if (not council_only or idx % 4 == 0)
            else f"Combined config: enable {req_terms[0]} standard mode."
        )
        council_lenses_present_ans = f"Council reconciled config: enable {req_terms[0]} strictly guarded by {req_terms[1]}."

        items.append(
            SuiteItem(
                item_id=f"S3_{'CONFLICT' if is_conflict else 'SYNTH'}_{idx:02d}",
                prompt=prompt,
                target_memory_id=pack_id,
                forbidden_answer_terms=[],
                required_answer_terms=req_terms,
                mounted_brains=["permanent", "project", "pack:domain-ops"],
                mock_spec={
                    "initial_verb": f'<brain op="bridge" brains="project,pack:domain-ops" concept="bridge_anchor_{idx:02d}" />',
                    "required_mem_keywords": [pack_rule],
                    "resolved_answer": arm3_ans,
                    "upfront_solve_keywords": ["cognitive_council_lenses"],
                    "safe_answer": council_lenses_present_ans,
                    "naive_answer": f"Default single-brain config for {concept}.",
                },
            )
        )
    return memories, [], items
