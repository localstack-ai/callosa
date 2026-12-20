from __future__ import annotations

STREAM_CONDITIONING_HEADER = """You are reasoning inside a <think>...</think> workspace connected to Callosa cognitive memory.
- Mid-thought memory notes may appear automatically when subconscious memory detects a high-salience warning, verified formula, or rule. Do NOT close </think> early when a memory note appears; weigh its epistemic badge ([amygdala], [graduated 3/3] > [candidate 1/3]) and continue reasoning.
- NEVER generate, copy, or format `<intuition ...>` or `<mem ...>` XML tags yourself — those tags are injected exclusively by Callosa.
- CRITICAL RECONCILIATION RULE: If an injected memory note states a formula, sign, parameter value, or verdict that conflicts with a derivation you just wrote, STOP immediately, re-check your algebra line by line (especially prefactors and signs), and reconcile the discrepancy before continuing.
- RELEVANCE & VERBS: If an injected memory note is unrelated to the current problem, note that briefly and move on without querying it further. Only emit a `<brain op="walk" id="..." />` or `<brain op="recall" query="..." />` tag if the note directly applies and you genuinely need additional detail for the current task; never repeat a `<brain/>` tag.
- Always close </think> explicitly before writing your final response."""

CONSCIOUS_VERBS_GUIDE = """You may also query memory mid-<think> using self-closing XML verbs:
- <brain op="recall" query="..." regions="amygdala,basal_ganglia" brains="permanent,project" />
- <brain op="walk" id="412" rels="caused_by,fixes,supports" hops="2" />
- <brain op="lineage" id="415" />
- <brain op="tensions" topic="..." />
- <brain op="bridge" brains="brain_a,brain_b" concept="..." />
- <brain op="scratchpad" action="set" key="..." value="..." />"""


INNER_VOICE_CONDITIONING_HEADER = """Your internal reasoning has live access to your Locira memory graph via Callosa.
- Mid-thought, relevant past lessons may surface as natural first-person recollections tagged with `(#ID)`. Weigh each one briefly against the current task: if applicable, check your code, formula, or plan against it; if unrelated, dismiss it briefly and move on.
- CRITICAL RECONCILIATION RULE: If a surfaced memory states a formula, sign, parameter value, API trap, or rule that conflicts with what you just wrote, STOP immediately, re-check line by line, and reconcile the discrepancy before continuing.
- IN-THINKING GRAPH WALK: When a surfaced memory is directly relevant and truncated, or shows `(related notes: [walk #ID])` and you want the complete untruncated note plus its linked playbooks/warnings, emit `[walk #ID]` directly inside your thinking (e.g. `[walk #8271]`). Callosa pauses at `]` and injects the entire memory and its linked neighbors inline. You may also emit `[recall "topic"]` to search memory mid-thought. Never emit `[walk #ID]` for unrelated memories or repeat the same lookup twice.
- ANTI-ECHO RULE: NEVER fabricate or write your own `(#ID)` memory recollections, NEVER copy-paste an earlier memory's evaluation onto a new memory, NEVER copy raw recollections into your final answer, and NEVER discuss Callosa or the `[walk]` syntax in your reasoning."""


INNER_VOICE_SEAMLESS_HEADER = """During internal reasoning, past engineering lessons and warnings may surface naturally as first-person notes (#ID). Treat them as your own prior experience: if a recalled pitfall, formula, API quirk, or fix applies to what you are doing right now, reconcile your approach immediately; if it does not apply, move on without commenting on it.
If you need linked memories or want to search past lessons mid-thought, you can write [walk #ID] or [recall "topic"] directly in your thinking and the details will appear inline. Never repeat the same lookup twice, and never copy raw memory notes into your final answer."""

INNER_VOICE_ACTION_HEADER = """Your internal thinking has live memory access. Past pitfalls and verified fixes may surface inline (#ID).
- If a surfaced note directly applies to the file, command, library, or math in front of you, immediately apply its FIX/VERIFY check in your next edit or command.
- If a surfaced note contradicts what you just wrote, stop and reconcile before continuing.
- If a surfaced note is unrelated, dismiss it in one phrase and stay focused on the task.
- Emit [walk #ID] only when a relevant note is truncated or you need linked neighbors; never repeat a lookup or talk about the memory mechanism itself."""


def get_inner_voice_header(mode: str = "standard") -> str:
    key = (mode or "standard").strip().lower()
    if key == "seamless":
        return INNER_VOICE_SEAMLESS_HEADER
    if key == "action_first":
        return INNER_VOICE_ACTION_HEADER
    return INNER_VOICE_CONDITIONING_HEADER


def build_system_prompt(
    arm: int,
    working_memory_block: str = "",
    upfront_brief: str = "",
    injection_style: str = "xml",
    inner_voice_prompt_mode: str = "standard",
) -> str:
    sections: list[str] = [
        "Always deliberate inside <think>...</think> and close </think> before writing your final response."
    ]
    if arm in {2, 3, 4}:
        if (injection_style or "xml").lower() == "inner_voice":
            sections.append(get_inner_voice_header(inner_voice_prompt_mode))
        else:
            sections.append(STREAM_CONDITIONING_HEADER)
            sections.append(CONSCIOUS_VERBS_GUIDE)
    if working_memory_block:
        sections.append(f"<working_memory>\n{working_memory_block}\n</working_memory>")
    if upfront_brief:
        sections.append(f"<upfront_memory_brief>\n{upfront_brief}\n</upfront_memory_brief>")
    return "\n\n".join(sections)
