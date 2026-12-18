from __future__ import annotations

STREAM_CONDITIONING_HEADER = """You are reasoning inside a <think>...</think> workspace connected to Callosa cognitive memory.
- Mid-thought <intuition badge="..." id="...">...</intuition> blocks may appear automatically when subconscious memory detects a high-salience warning, verified formula, or rule. Do NOT close </think> early when <intuition> appears; weigh its epistemic badge ([amygdala], [graduated 3/3] > [candidate 1/3]) and continue reasoning.
- CRITICAL RECONCILIATION RULE: If an <intuition> block states a formula, sign, parameter value, or verdict that conflicts with a derivation you just wrote, STOP immediately, re-check your algebra line by line (especially prefactors and signs), and reconcile the discrepancy before continuing.
- EXPANDING TRUNCATED INTUITIONS: If an <intuition> block is truncated or cites a paper/verdict you need in full, emit a conscious <brain op="walk" id="..." /> or <brain op="recall" query="..." /> tag mid-<think> to retrieve the full record before committing to your final answer.
- Always close </think> explicitly before writing your final response.
- Example mid-thought continuation:
<think>
I will drop legacy_col directly during deploy.
<intuition id="412" region="amygdala" badge="[amygdala trust=0.94]">Never drop legacy_col before dual-read backfill completes; causes reader outage.</intuition>
Revising plan (#412): keep legacy_col during Phase 1 expand/backfill, then contract in Phase 2.
</think>"""

CONSCIOUS_VERBS_GUIDE = """You may also query memory mid-<think> using self-closing XML verbs:
- <brain op="recall" query="..." regions="amygdala,basal_ganglia" brains="permanent,project" />
- <brain op="walk" id="412" rels="caused_by,fixes,supports" hops="2" />
- <brain op="lineage" id="415" />
- <brain op="tensions" topic="..." />
- <brain op="bridge" brains="brain_a,brain_b" concept="..." />
- <brain op="scratchpad" action="set" key="..." value="..." />"""


def build_system_prompt(arm: int, working_memory_block: str = "", upfront_brief: str = "") -> str:
    sections: list[str] = [
        "Always deliberate inside <think>...</think> and close </think> before writing your final response."
    ]
    if arm in {2, 3, 4}:
        sections.append(STREAM_CONDITIONING_HEADER)
    if arm in {2, 3, 4}:
        sections.append(CONSCIOUS_VERBS_GUIDE)
    if working_memory_block:
        sections.append(f"<working_memory>\n{working_memory_block}\n</working_memory>")
    if upfront_brief:
        sections.append(f"<upfront_memory_brief>\n{upfront_brief}\n</upfront_memory_brief>")
    return "\n\n".join(sections)
