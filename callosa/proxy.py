from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import copy
import inspect
import json
import os
import pathlib
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from callosa.attribution import AttributionLogger
from callosa.config import CallosaConfig
from callosa.gate import MetacognitiveGate
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate
from callosa.monitor import SubconsciousMonitor, estimate_tokens
from callosa.prompts import CONSCIOUS_VERBS_GUIDE, STREAM_CONDITIONING_HEADER
from callosa.verbs import format_intuition_block, format_mem_block, parse_verb_tag
from callosa.working_memory import WorkingMemory

_BRAIN_TAG_COMPLETE_RE = re.compile(r"<brain\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_NOISY_PROMPT_BLOCKS_RE = re.compile(
    r"<(?:locira_memory|memory_context|upfront_memory_brief|callosa_cognitive_layer)\b[^>]*>.*?</(?:locira_memory|memory_context|upfront_memory_brief|callosa_cognitive_layer)>",
    re.IGNORECASE | re.DOTALL,
)


def _clean_prompt_for_anchors(text: str) -> str:
    return _NOISY_PROMPT_BLOCKS_RE.sub(" ", text or "").strip()


def derive_upstream_base(endpoint: str) -> str:
    """Normalize an OpenAI-compatible endpoint URL to its .../v1 base URL."""
    raw = (endpoint or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/messages", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    if not path:
        path = "/v1"
    elif not path.endswith("/v1") and "/v1/" not in path:
        path = f"{path}/v1"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def extract_latest_user_text(messages: list[dict[str, Any]]) -> str:
    """Extract plain text from the most recent user message (supports multimodal parts)."""
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    parts.append(str(part["text"]))
            return "\n".join(parts).strip()
    return ""


def strip_echoed_prefix(tok: str, remaining_prefix: str) -> tuple[str, str]:
    """Strip echoed reasoning_content prefix from Radiance/vLLM prefix continuations."""
    if not remaining_prefix or not tok:
        return tok, remaining_prefix
    if tok.startswith(remaining_prefix):
        return tok[len(remaining_prefix) :], ""
    if remaining_prefix.startswith(tok):
        return "", remaining_prefix[len(tok) :]
    # Server did not echo prefix (e.g., returns only newly generated delta tokens)
    return tok, ""


def build_proxy_conditioning_block(
    arm: int,
    wm_json: str = "",
    upfront_brief: str = "",
    council_notes: list[str] | None = None,
) -> str:
    """Build compact Callosa cognitive conditioning block without overriding agent persona or tools."""
    sections: list[str] = []
    if arm in {2, 3, 4}:
        sections.append(STREAM_CONDITIONING_HEADER)
        sections.append(CONSCIOUS_VERBS_GUIDE)
    if wm_json:
        sections.append(f"<working_memory>\n{wm_json}\n</working_memory>")
    if upfront_brief:
        sections.append(f"<upfront_memory_brief>\n{upfront_brief}\n</upfront_memory_brief>")
    if council_notes:
        sections.append("<cognitive_council_lenses>\n" + "\n".join(council_notes) + "\n</cognitive_council_lenses>")
    return "\n\n".join(sections)


def inject_callosa_system_context(messages: list[dict[str, Any]], callosa_block: str) -> list[dict[str, Any]]:
    """Return a copy of messages with Callosa cognitive context appended to the system prompt."""
    out = copy.deepcopy(messages or [])
    if not callosa_block.strip():
        return out
    wrapped = f"<callosa_cognitive_layer>\n{callosa_block.strip()}\n</callosa_cognitive_layer>"
    for msg in out:
        if msg.get("role") in {"system", "developer"}:
            c = msg.get("content")
            if isinstance(c, str):
                msg["content"] = f"{c.rstrip()}\n\n{wrapped}" if c.strip() else wrapped
                return out
            if isinstance(c, list):
                c.append({"type": "text", "text": f"\n\n{wrapped}"})
                return out
    out.insert(0, {"role": "system", "content": wrapped})
    return out


async def _emit_proxy(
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


def _make_chunk(
    chunk_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def _make_text_chunk(
    chunk_id: str,
    created: int,
    model: str,
    text: str,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


class OpenAICognitiveProxy:
    """In-between OpenAI-compatible proxy adding Callosa subconscious interrupts & conscious verbs."""

    def __init__(
        self,
        config: CallosaConfig,
        mounted_brains: list[str] | None,
        arm: int,
        upstream_base_url: str,
        api_key: str = "",
        db_paths: list[str] | None = None,
        traces_dir: pathlib.Path | str = "traces",
        on_event: Callable[[dict[str, Any]], Any] | None = None,
        self_port: int | None = None,
    ) -> None:
        self.config = config
        self.mounted_brains = list(config.locira.default_layers) if mounted_brains is None else list(mounted_brains)
        self.arm = arm
        self.upstream_base_url = derive_upstream_base(upstream_base_url)
        self.api_key = api_key
        self.db_paths = db_paths
        self.traces_dir = pathlib.Path(traces_dir)
        self.on_event = on_event
        self.self_port = self_port

        if self.config.transport.mode != "mock":
            self._validate_not_self_loop()

    def _validate_not_self_loop(self) -> None:
        if not self.upstream_base_url:
            raise ValueError("Upstream LLM endpoint is empty")
        if self.self_port is None:
            return
        parsed = urlparse(self.upstream_base_url)
        host = (parsed.hostname or "").lower()
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if host in {"127.0.0.1", "localhost", "0.0.0.0"} and port == self.self_port:
            raise ValueError(
                f"Upstream URL {self.upstream_base_url} points to Callosa's own port ({self.self_port}). "
                "Point Callosa's upstream endpoint to your LLM server (e.g. http://127.0.0.1:8000/v1/chat/completions)."
            )

    def _auth_headers(self, incoming_auth: str = "") -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = (
            self.api_key.strip()
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
            or ""
        )
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif incoming_auth:
            headers["Authorization"] = incoming_auth
        return headers

    def _build_continuation_messages(
        self,
        base_messages: list[dict[str, Any]],
        accumulated_reasoning: str,
        use_prefix: bool,
    ) -> list[dict[str, Any]]:
        if not accumulated_reasoning:
            return base_messages
        msgs = copy.deepcopy(base_messages)
        if use_prefix:
            msgs.append(
                {
                    "role": "assistant",
                    "reasoning_content": accumulated_reasoning,
                    "content": "",
                    "prefix": True,
                }
            )
            return msgs
        msgs.append({"role": "assistant", "content": f"<think>\n{accumulated_reasoning}\n</think>"})
        msgs.append(
            {
                "role": "user",
                "content": (
                    "Continue reasoning from the injected Callosa memory block in your previous <think> trace "
                    "and complete your final response or tool call."
                ),
            }
        )
        return msgs

    async def _stream_mock_chunks(
        self,
        req_body: dict[str, Any],
        request_id: str,
        prompt_text: str,
        bridge: LociraBridge,
        attribution: AttributionLogger,
        profile: str,
    ) -> AsyncIterator[dict[str, Any]]:
        from callosa.gui_server import build_demo_mock_transport
        from callosa.runtime import CallosaRuntime

        t0 = time.perf_counter()
        model = str(req_body.get("model") or self.config.transport.model or "callosa-mock")
        created = int(time.time())
        chunk_id = f"chatcmpl-{request_id}"

        cfg_run = self.config.model_copy(deep=True)
        if not cfg_run.proxy.enable_upfront_in_proxy:
            cfg_run.locira.upfront_top_k = 0

        transport = build_demo_mock_transport()
        runtime = CallosaRuntime(cfg_run, bridge, transport, attribution=attribution)

        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _relay(evt: dict[str, Any]) -> None:
            etype = evt.get("type")
            if etype in {"upfront_recall", "council_lens", "subconscious_scan", "intuition", "conscious_verb"}:
                await _emit_proxy(self.on_event, etype, {"request_id": request_id, "profile": profile, **evt})
            if etype == "token":
                await q.put(evt)

        async def _run_task() -> None:
            try:
                res = await runtime.run(
                    prompt=prompt_text or "Hello",
                    arm=self.arm,
                    mounted_brains=self.mounted_brains,
                    on_event=_relay,
                )
                await q.put({"type": "_done", "result": res})
            finally:
                await q.put(None)

        task = asyncio.create_task(_run_task())
        in_think_stream = False
        hide_xml = bool(self.config.proxy.hide_injected_xml_downstream)
        yield _make_chunk(chunk_id, created, model, {"role": "assistant", "content": ""})
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.get("type") == "_done":
                    res = item["result"]
                    yield _make_chunk(chunk_id, created, model, {}, finish_reason="stop")
                    await _emit_proxy(
                        self.on_event,
                        "proxy_request_complete",
                        {
                            "request_id": request_id,
                            "profile": profile,
                            "arm": self.arm,
                            "model": model,
                            "wall_clock_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "scans": len(res.scan_latencies_ms),
                            "intuitions": res.subconscious_interrupts,
                            "conscious_calls": res.conscious_calls,
                            "tool_calls_count": 0,
                            "finish_reason": "stop",
                            "trace_path": res.trace_path,
                        },
                    )
                    break
                tok = str(item.get("chunk") or "")
                if hide_xml and (tok.lstrip().startswith("<intuition ") or tok.lstrip().startswith("<mem ")):
                    continue
                if "<think>" in tok:
                    in_think_stream = True
                    tok = tok.replace("<think>\n", "").replace("<think>", "")
                if "</think>" in tok:
                    before, after = tok.split("</think>", 1)
                    if before:
                        yield _make_chunk(chunk_id, created, model, {"reasoning_content": before, "reasoning": before})
                    in_think_stream = False
                    if after.lstrip("\n"):
                        yield _make_chunk(chunk_id, created, model, {"content": after.lstrip("\n")})
                    continue
                if tok:
                    if in_think_stream:
                        yield _make_chunk(chunk_id, created, model, {"reasoning_content": tok, "reasoning": tok})
                    else:
                        yield _make_chunk(chunk_id, created, model, {"content": tok})
        finally:
            if not task.done():
                task.cancel()

    async def stream_chat_completion(
        self,
        req_body: dict[str, Any],
        profile: str = "default",
        auth_header: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        t_start = time.perf_counter()
        request_id = f"proxy_{self.arm}_{uuid.uuid4().hex[:10]}"
        raw_messages = list(req_body.get("messages") or [])
        prompt_text = extract_latest_user_text(raw_messages)
        model = str(req_body.get("model") or self.config.transport.model or "local")
        tools = req_body.get("tools") or []

        await _emit_proxy(
            self.on_event,
            "proxy_request_start",
            {
                "request_id": request_id,
                "profile": profile,
                "model": model,
                "arm": self.arm,
                "mounted_brains": list(self.mounted_brains),
                "stream": bool(req_body.get("stream", False)),
                "has_tools": bool(tools),
                "tool_count": len(tools) if isinstance(tools, list) else 0,
                "prompt_preview": prompt_text[:220],
            },
        )

        bridge = LociraBridge(self.config.locira, db_paths=self.db_paths)
        attribution = AttributionLogger(trace_dir=self.traces_dir)
        scans_count = 0
        intuitions_count = 0
        conscious_calls = 0
        tool_calls_seen = 0
        last_finish_reason: str | None = None

        try:
            if (self.config.transport.mode or "").lower() == "mock":
                async for ch in self._stream_mock_chunks(req_body, request_id, prompt_text, bridge, attribution, profile):
                    yield ch
                return

            headers = self._auth_headers(auth_header)
            upstream_url = f"{self.upstream_base_url}/chat/completions"

            # Arm 0 or 0 mounted brains: transparent pass-through
            if self.arm == 0 or len(self.mounted_brains) == 0:
                passthru_body = {**req_body, "stream": True}
                async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                    async with client.stream("POST", upstream_url, headers=headers, json=passthru_body) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            chunk = json.loads(raw)
                            choices = chunk.get("choices") or []
                            if choices:
                                if choices[0].get("finish_reason"):
                                    last_finish_reason = choices[0]["finish_reason"]
                                delta = choices[0].get("delta") or {}
                                if delta.get("tool_calls"):
                                    tool_calls_seen += len(delta["tool_calls"])
                            yield chunk
                await _emit_proxy(
                    self.on_event,
                    "proxy_request_complete",
                    {
                        "request_id": request_id,
                        "profile": profile,
                        "arm": self.arm,
                        "model": model,
                        "wall_clock_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                        "scans": 0,
                        "intuitions": 0,
                        "conscious_calls": 0,
                        "tool_calls_count": tool_calls_seen,
                        "finish_reason": last_finish_reason or "stop",
                        "trace_path": "",
                    },
                )
                return

            # Arms 1..4: prepare cognitive layers
            clean_anchor_prompt = _clean_prompt_for_anchors(prompt_text) or prompt_text or "Agent turn"
            wm = WorkingMemory.from_prompt(clean_anchor_prompt, mounted_brains=self.mounted_brains)
            gate = MetacognitiveGate(self.config.gate)
            monitor = SubconsciousMonitor(
                self.config.monitor,
                bridge,
                top_k=self.config.locira.subconscious_top_k,
            )
            enable_verbs = self.arm in {2, 3, 4}
            enable_subconscious = self.arm in {3, 4}
            enable_upfront = bool(self.config.proxy.enable_upfront_in_proxy) and self.config.locira.upfront_top_k > 0
            hide_xml = bool(self.config.proxy.hide_injected_xml_downstream)

            council_notes: list[str] | None = None
            upfront_brief = ""

            if self.arm == 4:
                lenses = [
                    ("Practitioner", ["basal_ganglia", "pfc"], "Propose the proven operational workflow."),
                    ("Skeptic", ["amygdala"], "Audit strictly for failure traps, stale anchors, and safety hazards."),
                    ("Explorer", ["neocortex", "hippocampus"], "Identify cross-brain bridges and alternative syntheses."),
                ]
                council_notes = []
                for lens_name, regions, directive in lenses:
                    cands = await bridge.recall(query=prompt_text or "task", brains=self.mounted_brains, regions=regions, top_k=3)
                    if lens_name == "Explorer" and len(self.mounted_brains) >= 2:
                        bridged = await bridge.bridge_async(brains=self.mounted_brains, concept=prompt_text or "task")
                        seen_keys = {(c.item.brain, c.item.id) for c in cands}
                        for bi in bridged:
                            if (bi.brain, bi.id) not in seen_keys:
                                cands.append(Candidate(item=bi, similarity=0.6))
                    for c in cands:
                        wm.record_memory(c.item, channel="upfront")
                    slice_summary = "; ".join(
                        f"#{c.item.id} {c.item.epistemic_badge()} {c.item.title}: {c.item.content}" for c in cands
                    ) or "No specific memories in slice."
                    council_notes.append(f"[{lens_name} Lens ({','.join(regions)})]: {directive} Evidence: {slice_summary}")
                    await _emit_proxy(
                        self.on_event,
                        "council_lens",
                        {
                            "request_id": request_id,
                            "profile": profile,
                            "lens": lens_name,
                            "regions": regions,
                            "items": [
                                {"id": c.item.id, "brain": c.item.brain, "region": c.item.region, "title": c.item.title}
                                for c in cands
                            ],
                        },
                    )
            elif enable_upfront:
                cands = await bridge.recall(
                    query=prompt_text or "task",
                    brains=self.mounted_brains,
                    top_k=self.config.locira.upfront_top_k,
                )
                if cands:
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
                    upfront_brief = "\n".join(lines)
                    await _emit_proxy(
                        self.on_event,
                        "upfront_recall",
                        {"request_id": request_id, "profile": profile, "items": items_meta},
                    )

            for cm in wm.cited_memories:
                gate.mark_delivered(cm.brain, cm.id, cm.summary)

            wm_json = wm.compact_json() if self.arm in {2, 3, 4} else ""
            callosa_block = build_proxy_conditioning_block(
                arm=self.arm,
                wm_json=wm_json,
                upfront_brief=upfront_brief,
                council_notes=council_notes,
            )
            base_messages = inject_callosa_system_context(raw_messages, callosa_block)

            max_segments = 1 + (self.config.verbs.max_conscious_calls if enable_verbs else 0) + (
                self.config.gate.max_subconscious_interrupts if enable_subconscious else 0
            )

            cont_mode = (self.config.proxy.continuation_mode or "auto").lower()
            use_prefix = cont_mode in {"auto", "prefix"}
            use_cache_prompt = bool(self.config.proxy.cache_prompt)

            accumulated_reasoning = ""
            clause_index = 0
            prefix_resumes = 0
            bounded_fallbacks = 0
            chunk_id_ref = f"chatcmpl-{request_id}"
            created_ref = int(time.time())
            model_ref = model

            async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                for seg_idx in range(max_segments):
                    pending_injection_text: str | None = None

                    # Up to 2 tries on a segment if 'auto' falls back from prefix/cache_prompt HTTP 400/422
                    for _attempt in range(2):
                        seg_messages = self._build_continuation_messages(
                            base_messages,
                            accumulated_reasoning,
                            use_prefix=use_prefix,
                        )
                        upstream_body: dict[str, Any] = {
                            **req_body,
                            "messages": seg_messages,
                            "stream": True,
                        }
                        if use_cache_prompt and "cache_prompt" not in req_body:
                            upstream_body["cache_prompt"] = True

                        segment_reasoning = ""
                        in_reasoning = True
                        saw_output_phase = False
                        remaining_echo_prefix = accumulated_reasoning if (seg_idx > 0 and use_prefix) else ""
                        retry_without_prefix = False

                        async with client.stream("POST", upstream_url, headers=headers, json=upstream_body) as resp:
                            if resp.status_code in {400, 422} and cont_mode == "auto" and (use_prefix or use_cache_prompt):
                                use_prefix = False
                                use_cache_prompt = False
                                bounded_fallbacks += 1
                                retry_without_prefix = True
                                continue
                            resp.raise_for_status()
                            if seg_idx > 0:
                                resume_mode = "prefix" if use_prefix else "bounded"
                                if use_prefix:
                                    prefix_resumes += 1
                                else:
                                    bounded_fallbacks += 1
                                await _emit_proxy(
                                    self.on_event,
                                    "continuation_resume",
                                    {"request_id": request_id, "profile": profile, "mode": resume_mode, "segment": seg_idx},
                                )

                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                raw = line[5:].strip()
                                if raw == "[DONE]":
                                    break
                                chunk = json.loads(raw)
                                if chunk.get("id"):
                                    chunk_id_ref = str(chunk["id"])
                                if chunk.get("created"):
                                    created_ref = int(chunk["created"])
                                if chunk.get("model"):
                                    model_ref = str(chunk["model"])

                                choices = chunk.get("choices") or []
                                if not choices:
                                    yield chunk
                                    continue
                                c0 = choices[0]
                                delta = c0.get("delta") or {}
                                if c0.get("finish_reason"):
                                    last_finish_reason = c0["finish_reason"]

                                reasoning_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                content_tok = delta.get("content") or ""
                                tool_calls_delta = delta.get("tool_calls")

                                if tool_calls_delta:
                                    tool_calls_seen += len(tool_calls_delta)
                                    in_reasoning = False
                                    saw_output_phase = True

                                if content_tok:
                                    if not reasoning_tok and in_reasoning and not saw_output_phase:
                                        if "<think>" in content_tok or "<think>" in segment_reasoning:
                                            if "</think>" in content_tok:
                                                pre, _post = content_tok.split("</think>", 1)
                                                reasoning_tok = pre.replace("<think>", "")
                                                in_reasoning = False
                                                saw_output_phase = True
                                            else:
                                                reasoning_tok = content_tok.replace("<think>", "")
                                        else:
                                            in_reasoning = False
                                            saw_output_phase = True
                                    else:
                                        in_reasoning = False
                                        saw_output_phase = True

                                if saw_output_phase or not in_reasoning:
                                    yield chunk
                                    continue

                                if reasoning_tok:
                                    if remaining_echo_prefix:
                                        stripped_tok, remaining_echo_prefix = strip_echoed_prefix(
                                            reasoning_tok, remaining_echo_prefix
                                        )
                                        if not stripped_tok:
                                            continue
                                        reasoning_tok = stripped_tok
                                        # Emit stripped chunk cleanly downstream
                                        out_chunk = copy.deepcopy(chunk)
                                        d_out = out_chunk["choices"][0]["delta"]
                                        if "reasoning_content" in d_out:
                                            d_out["reasoning_content"] = reasoning_tok
                                        if "reasoning" in d_out:
                                            d_out["reasoning"] = reasoning_tok
                                    else:
                                        out_chunk = chunk

                                    segment_reasoning += reasoning_tok
                                    accumulated_reasoning += reasoning_tok
                                    yield out_chunk

                                    # 1. Check conscious <brain .../> verb inside reasoning stream
                                    if enable_verbs and conscious_calls < self.config.verbs.max_conscious_calls:
                                        match = _BRAIN_TAG_COMPLETE_RE.search(segment_reasoning[-300:])
                                        if match:
                                            verb = parse_verb_tag(match.group(0))
                                            if verb is not None:
                                                conscious_calls += 1
                                                if verb.op == "scratchpad":
                                                    wm.apply_scratchpad(
                                                        action=verb.attrs.get("action", "set"),
                                                        key=verb.attrs.get("key", "note"),
                                                        value=verb.attrs.get("value", ""),
                                                    )
                                                    mem_block = f'<mem op="scratchpad">updated {verb.attrs.get("key", "note")}</mem>'
                                                    items = []
                                                    note = ""
                                                else:
                                                    items, note = await bridge.execute_verb(verb, default_brains=self.mounted_brains)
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
                                                pending_injection_text = f"\n{mem_block}\n"
                                                attribution.log_event(
                                                    request_id,
                                                    "conscious_verb",
                                                    {"op": verb.op, "attrs": verb.attrs, "returned_ids": [i.id for i in items]},
                                                )
                                                await _emit_proxy(
                                                    self.on_event,
                                                    "conscious_verb",
                                                    {
                                                        "request_id": request_id,
                                                        "profile": profile,
                                                        "op": verb.op,
                                                        "attrs": verb.attrs,
                                                        "note": note,
                                                        "items": [
                                                            {
                                                                "id": it.id,
                                                                "brain": it.brain,
                                                                "region": it.region,
                                                                "title": it.title,
                                                            }
                                                            for it in items
                                                        ],
                                                    },
                                                )
                                                break

                                    # 2. Check subconscious monitor clause flush + gate
                                    if enable_subconscious:
                                        clause = monitor.push_chunk(reasoning_tok)
                                        if clause:
                                            clause_index += 1
                                            q_t, cands, lat_ms = await monitor.scan_clause(clause, wm)
                                            scans_count += 1
                                            tok_offset = estimate_tokens(accumulated_reasoning)
                                            decision = gate.evaluate(
                                                candidates=cands,
                                                wm=wm,
                                                current_token_offset=tok_offset,
                                                scan_latency_ms=lat_ms,
                                            )
                                            scan_payload = {
                                                "request_id": request_id,
                                                "profile": profile,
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
                                            attribution.log_event(request_id, "subconscious_scan", scan_payload)
                                            await _emit_proxy(self.on_event, "subconscious_scan", scan_payload)

                                            if decision.fire and decision.winner is not None:
                                                winner_item = decision.winner.item
                                                intuitions_count += 1
                                                wm.record_memory(winner_item, channel="subconscious")
                                                intuition_block = format_intuition_block(
                                                    winner_item,
                                                    max_tokens=self.config.gate.whisper_max_tokens,
                                                )
                                                pending_injection_text = f"\n{intuition_block}\n"
                                                gate.last_interrupt_token = estimate_tokens(accumulated_reasoning + pending_injection_text)
                                                bridge.fire_telemetry(
                                                    "intuition",
                                                    {"id": winner_item.id, "region": winner_item.region},
                                                )
                                                await _emit_proxy(
                                                    self.on_event,
                                                    "intuition",
                                                    {
                                                        "request_id": request_id,
                                                        "profile": profile,
                                                        "memory_id": winner_item.id,
                                                        "brain": winner_item.brain,
                                                        "region": winner_item.region,
                                                        "badge": winner_item.epistemic_badge(),
                                                        "title": winner_item.title,
                                                        "normalized_ratio": round(decision.winner.normalized_ratio, 3),
                                                    },
                                                )
                                                break
                                else:
                                    yield chunk

                        if not retry_without_prefix:
                            break

                    if pending_injection_text is not None:
                        accumulated_reasoning += pending_injection_text
                        if not hide_xml:
                            yield _make_chunk(
                                chunk_id_ref,
                                created_ref,
                                model_ref,
                                {"reasoning_content": pending_injection_text, "reasoning": pending_injection_text},
                            )
                        monitor.reset()
                        continue

                    break

            await _emit_proxy(
                self.on_event,
                "proxy_request_complete",
                {
                    "request_id": request_id,
                    "profile": profile,
                    "arm": self.arm,
                    "model": model_ref,
                    "wall_clock_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "scans": scans_count,
                    "intuitions": intuitions_count,
                    "conscious_calls": conscious_calls,
                    "tool_calls_count": tool_calls_seen,
                    "prefix_resumes": prefix_resumes,
                    "bounded_fallbacks": bounded_fallbacks,
                    "finish_reason": last_finish_reason or "stop",
                    "trace_path": str(attribution.trace_path(request_id)),
                },
            )
        except Exception as exc:
            await _emit_proxy(
                self.on_event,
                "proxy_request_error",
                {"request_id": request_id, "profile": profile, "error": str(exc)},
            )
            raise
        finally:
            await bridge.aclose()

    async def complete_chat_non_streaming(
        self,
        req_body: dict[str, Any],
        profile: str = "default",
        auth_header: str = "",
    ) -> dict[str, Any]:
        """Aggregate streamed cognitive proxy chunks into a standard OpenAI chat.completion JSON payload."""
        comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model = str(req_body.get("model") or self.config.transport.model or "local")
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage: dict[str, Any] | None = None

        async for chunk in self.stream_chat_completion(req_body, profile=profile, auth_header=auth_header):
            if chunk.get("id"):
                comp_id = str(chunk["id"])
            if chunk.get("created"):
                created = int(chunk["created"])
            if chunk.get("model"):
                model = str(chunk["model"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if rc:
                reasoning_parts.append(str(rc))
            ct = delta.get("content") or ""
            if ct:
                content_parts.append(str(ct))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": tc.get("id") or f"call_{idx}", "type": tc.get("type") or "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                if tc.get("type"):
                    slot["type"] = str(tc["type"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else (None if tool_calls_by_idx else ""),
        }
        if reasoning_parts:
            full_r = "".join(reasoning_parts)
            message["reasoning_content"] = full_r
            message["reasoning"] = full_r
        if tool_calls_by_idx:
            message["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]

        resp: dict[str, Any] = {
            "id": comp_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage:
            resp["usage"] = usage
        return resp

    async def stream_text_completion(
        self,
        req_body: dict[str, Any],
        profile: str = "default",
        auth_header: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Mode A KV append-forward interception for /v1/completions callers."""
        t_start = time.perf_counter()
        request_id = f"proxy_kv_{self.arm}_{uuid.uuid4().hex[:8]}"
        base_prompt = str(req_body.get("prompt") or "")
        model = str(req_body.get("model") or self.config.transport.model or "local")

        await _emit_proxy(
            self.on_event,
            "proxy_request_start",
            {
                "request_id": request_id,
                "profile": profile,
                "model": model,
                "arm": self.arm,
                "mounted_brains": list(self.mounted_brains),
                "stream": bool(req_body.get("stream", False)),
                "has_tools": False,
                "tool_count": 0,
                "prompt_preview": base_prompt[-220:],
            },
        )

        bridge = LociraBridge(self.config.locira, db_paths=self.db_paths)
        attribution = AttributionLogger(trace_dir=self.traces_dir)
        scans_count = 0
        intuitions_count = 0
        conscious_calls = 0
        last_finish_reason = "stop"

        try:
            headers = self._auth_headers(auth_header)
            upstream_url = f"{self.upstream_base_url}/completions"

            if self.arm == 0 or len(self.mounted_brains) == 0:
                passthru_body = {**req_body, "stream": True}
                async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                    async with client.stream("POST", upstream_url, headers=headers, json=passthru_body) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            yield json.loads(raw)
                return

            wm = WorkingMemory.from_prompt(_clean_prompt_for_anchors(base_prompt[-300:]) or "KV turn", mounted_brains=self.mounted_brains)
            gate = MetacognitiveGate(self.config.gate)
            monitor = SubconsciousMonitor(self.config.monitor, bridge, top_k=self.config.locira.subconscious_top_k)

            enable_verbs = self.arm in {2, 3, 4}
            enable_subconscious = self.arm in {3, 4}
            hide_xml = bool(self.config.proxy.hide_injected_xml_downstream)
            max_segments = 1 + (self.config.verbs.max_conscious_calls if enable_verbs else 0) + (
                self.config.gate.max_subconscious_interrupts if enable_subconscious else 0
            )

            accumulated_gen = ""
            in_think = "<think>" in base_prompt and "</think>" not in base_prompt.split("<think>")[-1]
            chunk_id_ref = f"cmpl-{request_id}"
            created_ref = int(time.time())
            model_ref = model

            async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                for _seg in range(max_segments):
                    seg_body = {
                        **req_body,
                        "prompt": base_prompt + accumulated_gen,
                        "stream": True,
                    }
                    if self.config.proxy.cache_prompt and "cache_prompt" not in req_body:
                        seg_body["cache_prompt"] = True

                    seg_text = ""
                    pending_injection: str | None = None

                    async with client.stream("POST", upstream_url, headers=headers, json=seg_body) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            chunk = json.loads(raw)
                            if chunk.get("id"):
                                chunk_id_ref = str(chunk["id"])
                            if chunk.get("created"):
                                created_ref = int(chunk["created"])
                            if chunk.get("model"):
                                model_ref = str(chunk["model"])
                            choices = chunk.get("choices") or []
                            if not choices:
                                yield chunk
                                continue
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                last_finish_reason = str(c0["finish_reason"])
                            tok = str(c0.get("text") or "")
                            if not tok:
                                yield chunk
                                continue

                            seg_text += tok
                            accumulated_gen += tok
                            if "<think>" in tok:
                                in_think = True
                            if "</think>" in tok:
                                in_think = False
                            yield chunk

                            if in_think and enable_verbs and conscious_calls < self.config.verbs.max_conscious_calls:
                                match = _BRAIN_TAG_COMPLETE_RE.search(seg_text[-300:])
                                if match:
                                    verb = parse_verb_tag(match.group(0))
                                    if verb is not None:
                                        conscious_calls += 1
                                        items, note = await bridge.execute_verb(verb, default_brains=self.mounted_brains)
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
                                        pending_injection = f"\n{mem_block}\n"
                                        await _emit_proxy(
                                            self.on_event,
                                            "conscious_verb",
                                            {"request_id": request_id, "profile": profile, "op": verb.op, "items": [{"id": i.id, "brain": i.brain, "region": i.region, "title": i.title} for i in items]},
                                        )
                                        break

                            if in_think and enable_subconscious:
                                clause = monitor.push_chunk(tok.replace("<think>", ""))
                                if clause:
                                    q_t, cands, lat_ms = await monitor.scan_clause(clause, wm)
                                    scans_count += 1
                                    decision = gate.evaluate(cands, wm, estimate_tokens(accumulated_gen), lat_ms)
                                    scan_payload = {
                                        "request_id": request_id,
                                        "profile": profile,
                                        "clause_index": scans_count,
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
                                    attribution.log_event(request_id, "subconscious_scan", scan_payload)
                                    await _emit_proxy(self.on_event, "subconscious_scan", scan_payload)
                                    if decision.fire and decision.winner is not None:
                                        winner_item = decision.winner.item
                                        intuitions_count += 1
                                        wm.record_memory(winner_item, channel="subconscious")
                                        pending_injection = f"\n{format_intuition_block(winner_item, max_tokens=self.config.gate.whisper_max_tokens)}\n"
                                        gate.last_interrupt_token = estimate_tokens(accumulated_gen + pending_injection)
                                        bridge.fire_telemetry("intuition", {"id": winner_item.id, "region": winner_item.region})
                                        await _emit_proxy(
                                            self.on_event,
                                            "intuition",
                                            {
                                                "request_id": request_id,
                                                "profile": profile,
                                                "memory_id": winner_item.id,
                                                "brain": winner_item.brain,
                                                "region": winner_item.region,
                                                "title": winner_item.title,
                                            },
                                        )
                                        break

                    if pending_injection is not None:
                        accumulated_gen += pending_injection
                        if not hide_xml:
                            yield _make_text_chunk(chunk_id_ref, created_ref, model_ref, pending_injection)
                        await _emit_proxy(
                            self.on_event,
                            "continuation_resume",
                            {"request_id": request_id, "profile": profile, "mode": "prefix", "segment": _seg + 1},
                        )
                        monitor.reset()
                        continue
                    break

            await _emit_proxy(
                self.on_event,
                "proxy_request_complete",
                {
                    "request_id": request_id,
                    "profile": profile,
                    "arm": self.arm,
                    "model": model_ref,
                    "wall_clock_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "scans": scans_count,
                    "intuitions": intuitions_count,
                    "conscious_calls": conscious_calls,
                    "tool_calls_count": 0,
                    "prefix_resumes": intuitions_count + conscious_calls,
                    "bounded_fallbacks": 0,
                    "finish_reason": last_finish_reason,
                    "trace_path": str(attribution.trace_path(request_id)),
                },
            )
        finally:
            await bridge.aclose()

    async def complete_text_non_streaming(
        self,
        req_body: dict[str, Any],
        profile: str = "default",
        auth_header: str = "",
    ) -> dict[str, Any]:
        comp_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model = str(req_body.get("model") or self.config.transport.model or "local")
        parts: list[str] = []
        finish_reason = "stop"
        async for chunk in self.stream_text_completion(req_body, profile=profile, auth_header=auth_header):
            if chunk.get("id"):
                comp_id = str(chunk["id"])
            if chunk.get("created"):
                created = int(chunk["created"])
            if chunk.get("model"):
                model = str(chunk["model"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            if c0.get("text"):
                parts.append(str(c0["text"]))
        return {
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": "".join(parts), "logprobs": None, "finish_reason": finish_reason}],
        }
