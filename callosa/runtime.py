from __future__ import annotations

import asyncio
from collections.abc import Callable
import inspect
import re
import time
import uuid
from typing import Any
from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.gate import MetacognitiveGate
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate, InjectedEvent, RunResult
from callosa.monitor import SubconsciousMonitor, estimate_tokens
from callosa.prompts import build_system_prompt
from callosa.transport.base import TransportAdapter
from callosa.verbs import format_intuition_block, format_mem_block, parse_verb_tag
from callosa.working_memory import WorkingMemory


async def _emit(
    on_event: Callable[[dict[str, Any]], Any] | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    if on_event is None:
        return
    try:
        res = on_event({"type": event_type, **payload})
        if inspect.isawaitable(res):
            await res
    except Exception:
        pass


def _wm_snapshot(wm: WorkingMemory) -> dict[str, Any]:
    return {
        "goal": wm.goal,
        "mounted_brains": list(wm.mounted_brains),
        "entity_anchors": list(wm.entity_anchors),
        "constraints": list(wm.constraints),
        "cited_memories": [c.model_dump() for c in wm.cited_memories],
        "open_tensions": list(wm.open_tensions),
        "scratch": dict(wm.scratch),
    }


_INJECTED_TAG_RE = re.compile(
    r"<(?:intuition|mem)\b[^>]*>.*?</(?:intuition|mem)>|<(?:brain|mem)\b[^>]*/>",
    re.IGNORECASE | re.DOTALL,
)


def _strip_injected_tags(text: str) -> str:
    cleaned = _INJECTED_TAG_RE.sub("", text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def split_think_and_answer(full_text: str) -> tuple[str, str]:
    if "<think>" in full_text:
        after_open = full_text.split("<think>", 1)[1]
        if "</think>" in after_open:
            think_part, ans_part = after_open.split("</think>", 1)
            return think_part.strip(), _strip_injected_tags(ans_part)
        # Unclosed <think>: detect transition to final Markdown document (# Title) if present
        matches = list(re.finditer(r"(?m)^#\s+\S", after_open))
        if matches and matches[-1].start() >= 100:
            split_idx = matches[-1].start()
            return after_open[:split_idx].strip(), _strip_injected_tags(after_open[split_idx:])
        return after_open.strip(), _strip_injected_tags(after_open)
    # Fallback for models that omit <think> tags before a final Markdown heading
    matches = list(re.finditer(r"(?m)^#\s+\S", full_text))
    if matches and matches[-1].start() >= 200:
        split_idx = matches[-1].start()
        return full_text[:split_idx].strip(), _strip_injected_tags(full_text[split_idx:])
    return "", _strip_injected_tags(full_text)


class CallosaRuntime:
    """Dual-Stream Cognitive Runtime supporting Arms 0, 1, 2, 3, and 4 (Cognitive Council)."""

    def __init__(
        self,
        config: CallosaConfig,
        bridge: LociraBridge,
        transport: TransportAdapter,
        attribution: AttributionLogger | None = None,
    ) -> None:
        self.config = config
        self.bridge = bridge
        self.transport = transport
        self.attribution = attribution or AttributionLogger()

    async def _build_upfront_brief(self, prompt: str, wm: WorkingMemory) -> tuple[str, list[dict[str, Any]]]:
        if self.config.locira.upfront_top_k <= 0:
            return "", []
        cands = await self.bridge.recall(
            query=prompt,
            brains=wm.mounted_brains,
            top_k=self.config.locira.upfront_top_k,
        )
        if not cands:
            return "", []
        lines: list[str] = []
        items_meta: list[dict[str, Any]] = []
        for c in cands:
            it = c.item
            wm.record_memory(it, channel="upfront")
            lines.append(f"- #{it.id} [{it.brain}/{it.region}] {it.epistemic_badge()} {it.title}: {it.content}")
            items_meta.append(
                {
                    "id": it.id,
                    "brain": it.brain,
                    "region": it.region,
                    "badge": it.epistemic_badge(),
                    "title": it.title,
                    "content": it.content,
                    "similarity": round(float(c.similarity), 3),
                }
            )
        return "\n".join(lines), items_meta

    async def run(
        self,
        prompt: str,
        arm: int = 3,
        mounted_brains: list[str] | None = None,
        working_memory: WorkingMemory | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        _emit_lifecycle: bool = True,
    ) -> RunResult:
        if arm == 4:
            return await self._run_council(
                prompt=prompt,
                mounted_brains=mounted_brains,
                working_memory=working_memory,
                on_event=on_event,
                cancel_event=cancel_event,
            )

        run_id = f"arm{arm}_{uuid.uuid4().hex[:10]}"
        t_start = time.perf_counter()
        brains = mounted_brains or list(self.config.locira.default_layers)
        wm = working_memory or WorkingMemory.from_prompt(prompt, mounted_brains=brains)

        if _emit_lifecycle:
            await _emit(
                on_event,
                "run_start",
                {
                    "run_id": run_id,
                    "arm": arm,
                    "mounted_brains": list(wm.mounted_brains),
                    "mode_label": getattr(self.transport, "mode_label", ""),
                    "model": self.config.transport.model,
                    "endpoint": self.config.transport.endpoint,
                },
            )

        enable_upfront = arm in {1, 2, 3}
        enable_verbs = arm in {2, 3}
        enable_subconscious = arm == 3

        gate = MetacognitiveGate(self.config.gate)
        monitor = SubconsciousMonitor(
            self.config.monitor,
            self.bridge,
            top_k=self.config.locira.subconscious_top_k,
        )

        upfront_brief = ""
        if enable_upfront:
            upfront_brief, upfront_items = await self._build_upfront_brief(prompt, wm)
            if upfront_items:
                await _emit(on_event, "upfront_recall", {"items": upfront_items})

        # Pre-populate session deduplication with upfront IDs so subconscious monitor only delivers deltas
        for cm in wm.cited_memories:
            gate.mark_delivered(cm.brain, cm.id, cm.summary)

        await _emit(on_event, "working_memory", _wm_snapshot(wm))

        wm_block = wm.compact_json() if arm in {2, 3} else ""
        system_prompt = build_system_prompt(arm=arm, working_memory_block=wm_block, upfront_brief=upfront_brief)

        is_local_kv_live = getattr(self.transport, "mode_label", "") == "Mode A (Local KV)"
        assistant_buffer = "<think>\n" if is_local_kv_live else ""
        in_think = assistant_buffer.startswith("<think>")
        if assistant_buffer:
            await _emit(on_event, "token", {"chunk": assistant_buffer, "in_think": True, "segment": 0})
        conscious_calls = 0
        clause_index = 0
        prefill_tokens = 0
        completion_tokens = 0
        scan_latencies: list[float] = []
        injections: list[InjectedEvent] = []
        was_cancelled = False

        max_segments = 1 + (self.config.verbs.max_conscious_calls if enable_verbs else 0) + (
            self.config.gate.max_subconscious_interrupts if enable_subconscious else 0
        )

        for seg_idx in range(max_segments):
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                break
            pending_intuition: str | None = None
            pending_winner_item = None
            pending_winner_ratio = 0.0
            interrupt_flag = False
            segment_emitted = ""

            stop_seqs = ["/>"] if enable_verbs else []
            is_local_kv = "Mode A" in getattr(self.transport, "mode_label", "")
            seg_prompt_tokens = estimate_tokens(system_prompt + " " + prompt + " " + assistant_buffer)
            if prefill_tokens == 0 or not is_local_kv:
                prefill_tokens += seg_prompt_tokens

            async for chunk in self.transport.stream_tokens(
                system_prompt=system_prompt,
                user_prompt=prompt,
                assistant_prefix=assistant_buffer,
                stop_sequences=stop_seqs,
                max_tokens=self.config.transport.max_tokens,
                temperature=self.config.transport.temperature,
                should_interrupt=lambda: interrupt_flag or (cancel_event is not None and cancel_event.is_set()),
            ):
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    break
                segment_emitted += chunk
                assistant_buffer += chunk
                completion_tokens += estimate_tokens(chunk)

                if "<think>" in assistant_buffer and "</think>" not in assistant_buffer:
                    in_think = True
                if "</think>" in assistant_buffer:
                    in_think = False

                await _emit(on_event, "token", {"chunk": chunk, "in_think": in_think, "segment": seg_idx})

                if enable_subconscious and in_think and not interrupt_flag:
                    # Only feed inner <think> tokens, ignoring tag markup
                    clean_chunk = chunk.replace("<think>", "")
                    clause = monitor.push_chunk(clean_chunk)
                    if clause:
                        clause_index += 1
                        q_t, cands, lat_ms = await monitor.scan_clause(clause, wm)
                        scan_latencies.append(lat_ms)
                        tok_offset = estimate_tokens(assistant_buffer)
                        decision = gate.evaluate(
                            candidates=cands,
                            wm=wm,
                            current_token_offset=tok_offset,
                            scan_latency_ms=lat_ms,
                        )
                        scan_payload = {
                            "clause_index": clause_index,
                            "clause": clause,
                            "grounded_query": q_t,
                            "latency_ms": round(lat_ms, 3),
                            "decision": decision.reason,
                            "top_ratio": round(decision.winner.normalized_ratio, 3) if decision.winner else 0.0,
                            "top_id": decision.winner.item.id if decision.winner else None,
                            "top_title": decision.winner.item.title if decision.winner else None,
                            "top_region": decision.winner.item.region if decision.winner else None,
                            "top_brain": decision.winner.item.brain if decision.winner else None,
                        }
                        self.attribution.log_event(run_id, "subconscious_scan", scan_payload)
                        await _emit(on_event, "subconscious_scan", scan_payload)
                        if decision.fire and decision.winner is not None:
                            pending_winner_item = decision.winner.item
                            pending_winner_ratio = round(decision.winner.normalized_ratio, 3)
                            pending_intuition = format_intuition_block(
                                pending_winner_item,
                                max_tokens=self.config.gate.whisper_max_tokens,
                            )
                            interrupt_flag = True

            if was_cancelled or (cancel_event is not None and cancel_event.is_set()):
                was_cancelled = True
                break

            # Check if stream stopped on a conscious <brain .../> verb
            # (Real vLLM/llama-server/Radiance APIs strip the `/>` stop sequence on match)
            if enable_verbs and conscious_calls < self.config.verbs.max_conscious_calls:
                tail_window = assistant_buffer[-260:]
                if not tail_window.rstrip().endswith("/>") and re.search(r"<brain\b[^>]*$", tail_window):
                    assistant_buffer += "/>"
                    await _emit(on_event, "token", {"chunk": "/>", "in_think": in_think, "segment": seg_idx})
                    tail_window = assistant_buffer[-260:]
                verb = parse_verb_tag(tail_window) if tail_window.rstrip().endswith("/>") else None
                if verb is not None:
                    conscious_calls += 1
                    note = ""
                    if verb.op == "scratchpad":
                        wm.apply_scratchpad(
                            action=verb.attrs.get("action", "set"),
                            key=verb.attrs.get("key", "note"),
                            value=verb.attrs.get("value", ""),
                        )
                        mem_block = f'<mem op="scratchpad">updated {verb.attrs.get("key", "note")}</mem>'
                        items = []
                    else:
                        items, note = await self.bridge.execute_verb(verb, default_brains=wm.mounted_brains)
                        for it in items:
                            wm.record_memory(it, channel="conscious")
                            gate.mark_delivered(it.brain, it.id, it.title)
                        mem_block = format_mem_block(
                            op=verb.op,
                            items=items,
                            note=note,
                            max_tokens=self.config.verbs.mem_max_tokens,
                            small_model_safe=self.config.verbs.small_model_safe,
                        )
                    injected_str = f"\n{mem_block}\n"
                    assistant_buffer += injected_str
                    await _emit(on_event, "token", {"chunk": injected_str, "in_think": in_think, "segment": seg_idx})
                    tok_now = estimate_tokens(assistant_buffer)
                    for it in items:
                        injections.append(
                            InjectedEvent(
                                memory_id=it.id,
                                channel="conscious",
                                region=it.region,
                                badge=it.epistemic_badge(),
                                summary=it.title,
                                clause_index=clause_index,
                                token_offset=tok_now,
                            )
                        )
                    self.attribution.log_event(
                        run_id,
                        "conscious_verb",
                        {"op": verb.op, "attrs": verb.attrs, "returned_ids": [i.id for i in items]},
                    )
                    await _emit(
                        on_event,
                        "conscious_verb",
                        {
                            "op": verb.op,
                            "attrs": verb.attrs,
                            "note": note,
                            "items": [
                                {
                                    "id": it.id,
                                    "brain": it.brain,
                                    "region": it.region,
                                    "badge": it.epistemic_badge(),
                                    "title": it.title,
                                    "content": it.content,
                                }
                                for it in items
                            ],
                            "clause_index": clause_index,
                            "token_offset": tok_now,
                        },
                    )
                    await _emit(on_event, "working_memory", _wm_snapshot(wm))
                    monitor.reset()
                    continue

            # Check if stream paused for a subconscious <intuition> interrupt
            if interrupt_flag and pending_intuition and pending_winner_item is not None:
                wm.record_memory(pending_winner_item, channel="subconscious")
                injected_str = f"\n{pending_intuition}\n"
                assistant_buffer += injected_str
                await _emit(on_event, "token", {"chunk": injected_str, "in_think": in_think, "segment": seg_idx})
                # Anchor cooldown AFTER the injected whisper so its own tokens do not burn cooldown
                tok_now = estimate_tokens(assistant_buffer)
                gate.last_interrupt_token = tok_now
                self.bridge.fire_telemetry(
                    "intuition",
                    {"id": pending_winner_item.id, "region": pending_winner_item.region},
                )
                injections.append(
                    InjectedEvent(
                        memory_id=pending_winner_item.id,
                        channel="subconscious",
                        region=pending_winner_item.region,
                        badge=pending_winner_item.epistemic_badge(),
                        summary=pending_winner_item.title,
                        clause_index=clause_index,
                        token_offset=tok_now,
                    )
                )
                await _emit(
                    on_event,
                    "intuition",
                    {
                        "memory_id": pending_winner_item.id,
                        "brain": pending_winner_item.brain,
                        "region": pending_winner_item.region,
                        "badge": pending_winner_item.epistemic_badge(),
                        "title": pending_winner_item.title,
                        "content": pending_winner_item.content,
                        "normalized_ratio": pending_winner_ratio,
                        "clause_index": clause_index,
                        "token_offset": tok_now,
                    },
                )
                await _emit(on_event, "working_memory", _wm_snapshot(wm))
                monitor.reset()
                continue

            # Otherwise generation reached natural EOS
            break

        think_text, answer_text = split_think_and_answer(assistant_buffer)
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        result = RunResult(
            run_id=run_id,
            arm=arm,
            prompt=prompt,
            think_text=think_text,
            answer_text=answer_text,
            full_text=assistant_buffer,
            think_tokens=estimate_tokens(think_text) if think_text else 0,
            prefill_tokens=prefill_tokens,
            completion_tokens=completion_tokens,
            wall_clock_ms=wall_ms,
            scan_latencies_ms=scan_latencies,
            conscious_calls=conscious_calls,
            subconscious_interrupts=gate.turn_interrupt_count,
            injections=injections,
            trace_path=str(self.attribution.trace_path(run_id)),
        )
        if was_cancelled and _emit_lifecycle:
            await _emit(on_event, "cancelled", {"run_id": run_id})
        if _emit_lifecycle:
            await _emit(
                on_event,
                "run_complete",
                {**result.model_dump(), "working_memory": _wm_snapshot(wm), "cancelled": was_cancelled},
            )
        return result

    async def _run_council(
        self,
        prompt: str,
        mounted_brains: list[str] | None = None,
        working_memory: WorkingMemory | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> RunResult:
        """Arm 4: Same-Weights Cognitive Council across Practitioner, Skeptic, and Explorer brain lenses."""
        t0 = time.perf_counter()
        brains = mounted_brains or list(self.config.locira.default_layers)
        council_run_id = f"arm4_{uuid.uuid4().hex[:10]}"
        await _emit(
            on_event,
            "run_start",
            {
                "run_id": council_run_id,
                "arm": 4,
                "mounted_brains": list(brains),
                "mode_label": getattr(self.transport, "mode_label", ""),
                "model": self.config.transport.model,
                "endpoint": self.config.transport.endpoint,
            },
        )
        lenses = [
            ("Practitioner", ["basal_ganglia", "pfc"], "Propose the proven operational workflow."),
            ("Skeptic", ["amygdala"], "Audit strictly for failure traps, stale anchors, and safety hazards."),
            ("Explorer", ["neocortex", "hippocampus"], "Identify cross-brain bridges and alternative syntheses."),
        ]
        lens_notes: list[str] = []
        total_prefill = 0
        total_comp = 0
        all_latencies: list[float] = []
        all_injections: list[InjectedEvent] = []

        for lens_name, regions, directive in lenses:
            if cancel_event is not None and cancel_event.is_set():
                break
            cands = await self.bridge.recall(query=prompt, brains=brains, regions=regions, top_k=3)
            # Also scan cross-brain bridge items for Explorer
            if lens_name == "Explorer" and len(brains) >= 2:
                bridged = await self.bridge.bridge_async(brains=brains, concept=prompt)
                seen_keys = {(c.item.brain, c.item.id) for c in cands}
                for bi in bridged:
                    if (bi.brain, bi.id) not in seen_keys:
                        cands.append(Candidate(item=bi, similarity=0.6))
            slice_summary = "; ".join(
                f"#{c.item.id} {c.item.epistemic_badge()} {c.item.title}: {c.item.content}" for c in cands
            ) or "No specific memories in slice."
            lens_notes.append(f"[{lens_name} Lens ({','.join(regions)})]: {directive} Evidence: {slice_summary}")
            await _emit(
                on_event,
                "council_lens",
                {
                    "lens": lens_name,
                    "regions": regions,
                    "directive": directive,
                    "items": [
                        {
                            "id": c.item.id,
                            "brain": c.item.brain,
                            "region": c.item.region,
                            "badge": c.item.epistemic_badge(),
                            "title": c.item.title,
                            "content": c.item.content,
                            "similarity": round(float(c.similarity), 3),
                        }
                        for c in cands
                    ],
                },
            )

        synth_prompt = (
            f"{prompt}\n\n<cognitive_council_lenses>\n"
            + "\n".join(lens_notes)
            + "\n</cognitive_council_lenses>\nSynthesize all three lenses, resolving conflicts in favor of [amygdala] safety constraints and [graduated 3/3] playbooks."
        )
        base_res = await self.run(
            prompt=synth_prompt,
            arm=3,
            mounted_brains=brains,
            working_memory=working_memory,
            on_event=on_event,
            cancel_event=cancel_event,
            _emit_lifecycle=False,
        )
        total_prefill += base_res.prefill_tokens * 2  # Account for parallel lens conditioning passes
        total_comp += base_res.completion_tokens
        all_latencies.extend(base_res.scan_latencies_ms)
        all_injections.extend(base_res.injections)

        base_res.arm = 4
        base_res.prompt = prompt
        base_res.prefill_tokens = total_prefill
        base_res.completion_tokens = total_comp
        base_res.wall_clock_ms = (time.perf_counter() - t0) * 1000.0
        was_cancelled = cancel_event is not None and cancel_event.is_set()
        if was_cancelled:
            await _emit(on_event, "cancelled", {"run_id": base_res.run_id})
        await _emit(
            on_event,
            "run_complete",
            {
                **base_res.model_dump(),
                "working_memory": _wm_snapshot(working_memory) if working_memory else None,
                "cancelled": was_cancelled,
            },
        )
        return base_res
