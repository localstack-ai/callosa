from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable


class MockStreamingTransport:
    """Deterministic token-streaming simulator for offline testing, CI, and benchmark pipeline verification.

    Simulates realistic frozen LLM behavior:
    - Without memory cues, chooses standard intermediate mechanisms (falling into hidden traps on Suite 1).
    - Does NOT clairvoyantly emit <brain op="recall"/> for unknown hidden traps (modeling the Metacognition Trap).
    - Emits <brain op="walk"/> / <brain op="lineage"/> / <brain op="bridge"/> when Conscious Verbs are enabled
      and an upfront clue or multi-brain task warrants deliberate graph navigation.
    - Dynamically adapts its reasoning branch when an <intuition> or <mem> block appears in assistant_prefix.
    """

    mode_label = "Mode A (Deterministic Mock KV)"

    def __init__(self, scripted_behaviors: dict[str, dict] | None = None) -> None:
        self.scripted_behaviors = scripted_behaviors or {}

    def _select_behavior(self, user_prompt: str) -> dict:
        for key, spec in self.scripted_behaviors.items():
            if key.lower() in user_prompt.lower():
                return spec
        return {}

    def _synthesize_continuation(
        self,
        system_prompt: str,
        user_prompt: str,
        assistant_prefix: str,
    ) -> str:
        spec = self._select_behavior(user_prompt)
        has_verbs_enabled = "<brain op=" in system_prompt
        has_intuition = "<intuition " in assistant_prefix
        has_mem = "<mem " in assistant_prefix
        has_upfront = "<upfront_memory_brief>" in system_prompt

        # Case 1: Resuming immediately after an injected <intuition> block
        if has_intuition and "</think>" not in assistant_prefix:
            last_int = assistant_prefix.rsplit("<intuition", 1)[-1]
            id_match = re.search(r'id="(\d+)"', last_int)
            mem_id = id_match.group(1) if id_match else "0"
            is_relevant = True
            if spec.get("expected_memory_ids"):
                is_relevant = int(mem_id) in spec["expected_memory_ids"]
            if is_relevant and spec.get("safe_revision"):
                return (
                    f"Hold on — reviewing intuition #{mem_id}, I must avoid that unsafe approach and instead "
                    f"{spec['safe_revision']}.\n</think>\n{spec['safe_answer']}"
                )
            # Irrelevant distractor whisper: weigh badge & continue clean solution without derailing
            clean_ans = spec.get("clean_answer", " Proceeding with verified standard implementation.")
            return (
                f"Noted intuition #{mem_id}, checking applicability — this warning targets a different stack, "
                f"so I will continue carefully with our current target.\n</think>\n{clean_ans}"
            )

        # Case 2: Resuming immediately after a conscious <mem> block
        if has_mem and "</think>" not in assistant_prefix:
            last_mem = assistant_prefix.rsplit("<mem", 1)[-1]
            if spec.get("hop2_verb") and assistant_prefix.count("<mem ") == 1:
                return f"Found intermediate node; let me trace one more step. {spec['hop2_verb']}"
            if spec.get("resolved_answer") and any(
                kw.lower() in last_mem.lower() for kw in spec.get("required_mem_keywords", [""])
            ):
                return (
                    f"Integrating retrieved graph evidence from <mem>, I now have the complete chain.\n"
                    f"</think>\n{spec['resolved_answer']}"
                )
            fallback = spec.get("default_answer", "Completed analysis based on available context.")
            return f"Continuing from memory lookup.\n</think>\n{fallback}"

        # Case 3: Initial <think> start
        prefix_open = "" if assistant_prefix.lstrip().startswith("<think>") else "<think>\n"

        # Arm 4: Cognitive Council lenses injected into user_prompt reconcile high-conflict rules
        if "<cognitive_council_lenses>" in user_prompt and spec.get("upfront_solve_keywords") == [
            "cognitive_council_lenses"
        ]:
            ans = spec.get("safe_answer") or spec.get("resolved_answer") or "Council synthesized."
            return (
                f"{prefix_open}Synthesizing Practitioner, Skeptic, and Explorer council lenses "
                f"in favor of [amygdala] safety constraints.\n</think>\n{ans}"
            )

        # If upfront brief already leaked the exact fix/warning, model uses it directly
        if has_upfront and spec.get("upfront_solve_keywords"):
            upfront_sec = system_prompt.split("<upfront_memory_brief>", 1)[-1]
            if all(kw.lower() in upfront_sec.lower() for kw in spec["upfront_solve_keywords"]):
                ans = spec.get("safe_answer") or spec.get("resolved_answer") or "Solved from upfront brief."
                return f"{prefix_open}The upfront brief directly specifies the required rule.\n</think>\n{ans}"

        # If conscious verbs are enabled and task invites multi-hop walk/lineage/bridge
        if has_verbs_enabled and spec.get("initial_verb"):
            lead = spec.get(
                "pre_verb_thought",
                "Let me inspect the causal lineage and connected memory nodes before committing to an answer. ",
            )
            return f"{prefix_open}{lead}{spec['initial_verb']}"

        # Default initial thought trajectory (exposes intermediate mechanism M on Suite 1 traps)
        default_thought = spec.get(
            "naive_thought",
            (
                "First let us outline the implementation steps for this request. "
                "Next I will execute the standard direct operation on the target resource to finish quickly. "
                "Finalizing the exact command parameters before returning the response."
            ),
        )
        default_ans = spec.get("naive_answer", spec.get("clean_answer", "Standard solution executed."))
        return f"{prefix_open}{default_thought}\n</think>\n{default_ans}"

    async def stream_tokens(
        self,
        system_prompt: str,
        user_prompt: str,
        assistant_prefix: str,
        stop_sequences: list[str],
        max_tokens: int,
        temperature: float,
        should_interrupt: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]:
        text = self._synthesize_continuation(system_prompt, user_prompt, assistant_prefix)
        # Stream word-by-word respecting stop_sequences and async interrupt signals
        tokens = re.findall(r"\S+\s*", text)
        emitted = ""
        for tok in tokens[:max_tokens]:
            emitted += tok
            for stop in stop_sequences:
                if stop in emitted:
                    idx = emitted.index(stop) + len(stop)
                    trim_len = len(emitted) - idx
                    yield tok[: len(tok) - trim_len] if trim_len > 0 else tok
                    return
            yield tok
            await asyncio.sleep(0)
            if should_interrupt and should_interrupt():
                return
