from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import copy
import hashlib
import inspect
import json
import os
import pathlib
import re
import threading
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
from callosa.monitor import (
    CodeContextTracker,
    SubconsciousMonitor,
    at_safe_injection_boundary,
    estimate_tokens,
    is_code_like_clause,
)
from callosa.prompts import CONSCIOUS_VERBS_GUIDE, STREAM_CONDITIONING_HEADER, get_inner_voice_header
from callosa.thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusDecision,
)
from callosa.verbs import (
    INLINE_VERB_RE,
    format_distilled_inner_voice,
    format_intuition_block,
    format_intuition_inner_voice,
    format_mem_block,
    format_mem_inner_voice,
    parse_verb_tag,
)
from callosa.working_memory import WorkingMemory, extract_entities

_BRAIN_TAG_COMPLETE_RE = re.compile(r"<brain\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_XML_MEMORY_BLOCKS_RE = re.compile(
    r"<(?:intuition|mem)\b[^>]*>.*?</(?:intuition|mem)\s*>|<mem\b[^>]*/>",
    re.IGNORECASE | re.DOTALL,
)
_XML_MEMORY_TAIL_RE = re.compile(r"<(?:intuition|mem)\b.*$", re.IGNORECASE | re.DOTALL)
_INLINE_MEMORY_HINTS_RE = re.compile(
    r"\([^()\n]{0,180}(?:via |related notes:\s*)\[walk #\d+\][^()\n]{0,40}(?:\)|$)"
    r"|\((?:linked fix|root cause|caveat|conflicting rule|updated rule|related playbook|linked note|optional linked note):\s*\"[^\"\n]{0,120}\"\s*[—–-]\s*(?:emit\s+)?\[walk #\d+\][^()\n]{0,40}(?:\)|$)"
    r"|\(Recalling from memory — (?:.*?)(?:\)|$)",
    re.IGNORECASE | re.DOTALL,
)
_CODE_SPAN_RE = re.compile(r"```(?:.*?```|.*$)|`[^`\n]*(?:`|$)", re.DOTALL)
_NOISY_PROMPT_BLOCKS_RE = re.compile(
    r"<(?:locira_memory|memory_context|upfront_memory_brief|callosa_cognitive_layer)\b[^>]*>.*?</(?:locira_memory|memory_context|upfront_memory_brief|callosa_cognitive_layer)>",
    re.IGNORECASE | re.DOTALL,
)


def _clean_prompt_for_anchors(text: str) -> str:
    return _NOISY_PROMPT_BLOCKS_RE.sub(" ", text or "").strip()


def _strip_xml_memory_blocks(text: str) -> str:
    """Strip complete/trailing <intuition> and <mem> blocks so embedded examples never trigger <brain/> verbs."""
    cleaned = _XML_MEMORY_BLOCKS_RE.sub(" ", text or "")
    return _XML_MEMORY_TAIL_RE.sub(" ", cleaned)


def _strip_injected_memory_blocks(text: str) -> str:
    """Strip XML memory blocks, inline inner-voice hints, and code spans so meta-mentions never self-trigger verbs."""
    cleaned = _INLINE_MEMORY_HINTS_RE.sub(" ", _strip_xml_memory_blocks(text))
    return _CODE_SPAN_RE.sub(" ", cleaned)


def _detect_newly_completed_verb(segment_text: str, latest_tok: str) -> str | None:
    """Detect an inline verb ONLY when completed by latest_tok, stripping full segment first.

    Stripping the entire segment (never a fixed trailing slice) prevents opening delimiters
    like `(truncated; ...)` or backtick code spans from sliding off a left window edge and
    exposing a historical `[walk #id]` 400 chars later.
    """
    if not latest_tok or ("]" not in latest_tok and ">" not in latest_tok):
        return None
    stripped = _strip_injected_memory_blocks(segment_text)
    if not stripped:
        return None
    min_end = max(0, len(stripped) - len(latest_tok) - 2)
    best: str | None = None
    for m in INLINE_VERB_RE.finditer(stripped):
        if m.end() >= min_end:
            best = m.group(0)
    return best


class _SessionDedupState:
    __slots__ = (
        "delivered_keys",
        "delivered_titles",
        "delivered_contents",
        "executed_verbs",
        "session_interrupts",
        "last_finish_reason",
        "updated_at",
    )

    def __init__(self) -> None:
        self.delivered_keys: set[tuple[str, int]] = set()
        self.delivered_titles: list[str] = []
        self.delivered_contents: list[str] = []
        self.executed_verbs: set[str] = set()
        self.session_interrupts: int = 0
        self.last_finish_reason: str = ""
        self.updated_at: float = time.monotonic()


_COMPACTION_SUMMARIZER_RE = re.compile(
    r"(?:context compaction|compaction summary|summarize (?:the|this|earlier) conversation|condense the conversation history)",
    re.IGNORECASE,
)


def _is_post_compaction_message(first_user_text: str) -> bool:
    head = first_user_text or ""
    return (
        "[CONTEXT COMPACTION" in head[:160]
        or "Earlier turns were compacted into the summary" in head[:300]
    )


def _is_compaction_summarizer_request(
    req_body: dict[str, Any],
    raw_messages: list[dict[str, Any]],
    first_user_text: str,
) -> bool:
    if req_body.get("tools"):
        return False
    non_sys_count = sum(1 for m in raw_messages if m.get("role") not in {"system", "developer"})
    if non_sys_count > 2 or _is_post_compaction_message(first_user_text):
        return False
    sys_text = ""
    for msg in raw_messages or []:
        if msg.get("role") in {"system", "developer"}:
            c = msg.get("content")
            if isinstance(c, str):
                sys_text = c
            elif isinstance(c, list):
                sys_text = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            break
    combined = f"{sys_text[:800]}\n{(first_user_text or '')[:800]}"
    return bool(_COMPACTION_SUMMARIZER_RE.search(combined))


def _stable_sys_key(profile: str, raw_messages: list[dict[str, Any]]) -> str:
    sys_text = ""
    for msg in raw_messages or []:
        if msg.get("role") in {"system", "developer"}:
            c = msg.get("content")
            if isinstance(c, str):
                sys_text = c
            elif isinstance(c, list):
                sys_text = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            break
    cleaned = _clean_prompt_for_anchors(sys_text)
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:24]
    return f"{profile}:sys:{digest}"


class _SessionDedupCache:
    """Thread-safe bounded cross-turn dedup cache keyed by conversation root."""

    def __init__(self, max_entries: int = 256, ttl_seconds: float = 7200.0) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _SessionDedupState] = {}
        self._latest_key_by_sys: dict[str, str] = {}
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds

    def _prune_locked(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if (now - v.updated_at) > self.ttl_seconds]
        for k in expired:
            self._entries.pop(k, None)
        while len(self._entries) >= self.max_entries:
            oldest_k = min(self._entries, key=lambda k: self._entries[k].updated_at)
            self._entries.pop(oldest_k, None)
        stale_sys = [sk for sk, target in self._latest_key_by_sys.items() if target not in self._entries]
        for sk in stale_sys:
            self._latest_key_by_sys.pop(sk, None)

    def bind_sys_key(self, sys_key: str, session_key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.setdefault(session_key, _SessionDedupState())
            st.updated_at = now
            self._latest_key_by_sys[sys_key] = session_key

    def resolve_compacted_key(self, sys_key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            target = self._latest_key_by_sys.get(sys_key)
            if target and target in self._entries:
                return target
            return None

    def should_preserve_retry(self, key: str, max_age_s: float = 300.0) -> bool:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.get(key)
            if st is None:
                return False
            return st.last_finish_reason in {"length", "aborted"} and (now - st.updated_at) <= max_age_s

    def record_finish_reason(self, key: str, finish_reason: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.get(key)
            if st is not None:
                st.updated_at = now
                st.last_finish_reason = finish_reason or ""

    def reset_key(self, key: str) -> None:
        with self._lock:
            self._entries[key] = _SessionDedupState()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._latest_key_by_sys.clear()

    def hydrate_gate(self, key: str, gate: MetacognitiveGate) -> set[str]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.get(key)
            if st is None:
                return set()
            st.updated_at = now
            gate.session_interrupt_count = st.session_interrupts
            for brain, item_id in st.delivered_keys:
                gate.mark_delivered(brain, item_id, "")
            for title in st.delivered_titles:
                gate.record_delivered_title(title)
            for content in st.delivered_contents:
                gate.record_delivered_content(content)
            return set(st.executed_verbs)

    def record_intuition(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.setdefault(key, _SessionDedupState())
            st.updated_at = now
            st.session_interrupts += 1

    def record_delivered(
        self,
        key: str,
        brain: str,
        item_id: int,
        title: str = "",
        content: str = "",
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.setdefault(key, _SessionDedupState())
            st.updated_at = now
            st.delivered_keys.add((brain or "project", item_id))
            if title and title not in st.delivered_titles:
                st.delivered_titles.append(title)
            snippet = f"{title} {content}".strip()[:800] if content else ""
            if snippet and snippet not in st.delivered_contents:
                if len(st.delivered_contents) >= 64:
                    st.delivered_contents.pop(0)
                st.delivered_contents.append(snippet)

    def record_verb(self, key: str, sig: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            st = self._entries.setdefault(key, _SessionDedupState())
            st.updated_at = now
            st.executed_verbs.add(sig)


_SESSION_DEDUP = _SessionDedupCache()


def reset_session_dedup_cache() -> None:
    _SESSION_DEDUP.clear()


def _session_dedup_key(profile: str, raw_messages: list[dict[str, Any]], first_user_text: str) -> str:
    sys_parts: list[str] = []
    for msg in raw_messages or []:
        if msg.get("role") in {"system", "developer"}:
            c = msg.get("content")
            if isinstance(c, str):
                sys_parts.append(c)
            elif isinstance(c, list):
                sys_parts.append(
                    "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                )
            break
    digest = hashlib.sha256(f"{sys_parts[0] if sys_parts else ''}\x00{first_user_text}".encode("utf-8")).hexdigest()[:24]
    return f"{profile}:{digest}"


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


def extract_first_user_text(messages: list[dict[str, Any]]) -> str:
    """Extract plain text from the first user message (keeps system working memory stable for KV caching)."""
    for msg in messages or []:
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


def _record_tool_call_deltas(
    seen_tool_calls: set[tuple[int, Any]],
    seg_idx: int,
    deltas: list[dict[str, Any]],
) -> None:
    """Track distinct streamed tool calls per segment without overcounting argument fragment chunks."""
    for pos, tc in enumerate(deltas):
        if "index" in tc and tc["index"] is not None:
            seen_tool_calls.add((seg_idx, int(tc["index"])))
        elif tc.get("id"):
            seen_tool_calls.add((seg_idx, str(tc["id"])))
        else:
            seen_tool_calls.add((seg_idx, pos))


def _extract_chunk_usage(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """Extract OpenAI `usage` or llama.cpp/Radiance `timings` metrics from a streamed chunk."""
    usage = chunk.get("usage")
    timings = chunk.get("timings")
    if isinstance(usage, dict) and usage:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        p_det = usage.get("prompt_tokens_details") or {}
        if "cached_tokens" in p_det and p_det.get("cached_tokens") is not None:
            cached_tokens = int(p_det.get("cached_tokens") or 0)
        elif isinstance(timings, dict) and timings.get("cache_n") is not None:
            cached_tokens = int(timings.get("cache_n") or 0)
        else:
            cached_tokens = 0
        c_det = usage.get("completion_tokens_details") or {}
        reasoning_tokens = int(c_det.get("reasoning_tokens") or 0)
        return {
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "source": "usage",
        }
    if isinstance(timings, dict) and timings:
        prompt_tokens = int(timings.get("prompt_n") or 0)
        cached_tokens = int(timings.get("cache_n") or 0)
        completion_tokens = int(timings.get("predicted_n") or 0)
        if prompt_tokens > 0 or completion_tokens > 0 or cached_tokens > 0:
            return {
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": 0,
                "total_tokens": prompt_tokens + completion_tokens,
                "source": "timings",
            }
    return None


class _UsageAccumulator:
    """Accumulates upstream segment usage without double-counting `timings` + `usage` chunks."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        self.upstream_segments = 0
        self.saw_usage = False

    def record_segment(self, seg_usage: dict[str, Any] | None, fallback_reasoning_text: str = "") -> None:
        self.upstream_segments += 1
        if seg_usage is not None:
            self.saw_usage = True
            pt = int(seg_usage.get("prompt_tokens") or 0)
            ct = int(seg_usage.get("completion_tokens") or 0)
            cached = min(pt, int(seg_usage.get("cached_tokens") or 0)) if pt > 0 else int(seg_usage.get("cached_tokens") or 0)
            rt = int(seg_usage.get("reasoning_tokens") or 0)
            tt = int(seg_usage.get("total_tokens") or (pt + ct))
            self.prompt_tokens += pt
            self.cached_tokens += cached
            self.completion_tokens += ct
            self.reasoning_tokens += rt
            self.total_tokens += tt
        elif fallback_reasoning_text:
            est = estimate_tokens(fallback_reasoning_text)
            self.completion_tokens += est
            self.reasoning_tokens += est
            self.total_tokens += est

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return round((self.cached_tokens / self.prompt_tokens) * 100.0, 2)

    def to_event_fields(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "upstream_segments": self.upstream_segments,
        }

    def to_openai_usage(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
        }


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
    injection_style: str = "inner_voice",
    inner_voice_prompt_mode: str = "standard",
) -> str:
    """Build compact Callosa cognitive conditioning block without overriding agent persona or tools."""
    sections: list[str] = []
    if arm in {2, 3, 4}:
        if (injection_style or "inner_voice").lower() == "inner_voice":
            sections.append(get_inner_voice_header(inner_voice_prompt_mode))
        else:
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
        thalamus: NeuralThalamusCoordinator | None = None,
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
        self._owns_thalamus = thalamus is None
        if thalamus is not None:
            self._thalamus: NeuralThalamusCoordinator | None = thalamus
        elif self.config.thalamus.mode != "off":
            self._thalamus = NeuralThalamusCoordinator.from_config_shared(self.config.thalamus)
        else:
            self._thalamus = None

        if self.config.transport.mode != "mock":
            self._validate_not_self_loop()

    def close(self) -> None:
        if self._owns_thalamus and self._thalamus is not None:
            self._thalamus.close()
            self._thalamus = None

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
        seen_tool_calls: set[tuple[int, Any]] = set()
        last_finish_reason: str | None = None
        acc = _UsageAccumulator()
        accumulated_reasoning = ""
        segment_reasoning = ""
        seg_usage: dict[str, Any] | None = None
        seg_recorded = False
        prefix_resumes = 0
        bounded_fallbacks = 0
        model_ref = model
        emitted_complete = False
        had_error = False
        session_key = ""

        try:
            if (self.config.transport.mode or "").lower() == "mock":
                async for ch in self._stream_mock_chunks(req_body, request_id, prompt_text, bridge, attribution, profile):
                    yield ch
                return

            headers = self._auth_headers(auth_header)
            upstream_url = f"{self.upstream_base_url}/chat/completions"

            # Arm 0 or 0 mounted brains: transparent pass-through
            if self.arm == 0 or len(self.mounted_brains) == 0:
                want_usage = "stream_options" not in req_body
                for attempt in range(2):
                    passthru_body = {**req_body, "stream": True}
                    if want_usage and "stream_options" not in passthru_body:
                        passthru_body["stream_options"] = {"include_usage": True}
                    seg_usage: dict[str, Any] | None = None
                    retry_without_stream_opts = False
                    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                        async with client.stream("POST", upstream_url, headers=headers, json=passthru_body) as resp:
                            if resp.status_code in {400, 422} and attempt == 0 and want_usage:
                                want_usage = False
                                retry_without_stream_opts = True
                                continue
                            resp.raise_for_status()
                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                raw = line[5:].strip()
                                if raw == "[DONE]":
                                    break
                                chunk = json.loads(raw)
                                cu = _extract_chunk_usage(chunk)
                                if cu is not None and (seg_usage is None or cu["source"] == "usage"):
                                    seg_usage = cu
                                choices = chunk.get("choices") or []
                                if choices:
                                    if choices[0].get("finish_reason"):
                                        last_finish_reason = choices[0]["finish_reason"]
                                    delta = choices[0].get("delta") or {}
                                    if delta.get("tool_calls"):
                                        _record_tool_call_deltas(seen_tool_calls, 0, delta["tool_calls"])
                                yield chunk
                    if not retry_without_stream_opts:
                        acc.record_segment(seg_usage)
                        break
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
                        "tool_calls_count": len(seen_tool_calls),
                        "finish_reason": last_finish_reason or "stop",
                        "trace_path": "",
                        **acc.to_event_fields(),
                    },
                )
                emitted_complete = True
                return

            # Arms 1..4: prepare cognitive layers
            # Anchor WorkingMemory on the first user turn so messages[0] stays byte-identical across turns (KV cache).
            first_user_text = extract_first_user_text(raw_messages) or prompt_text
            clean_anchor_prompt = _clean_prompt_for_anchors(first_user_text) or first_user_text or "Agent turn"
            wm = WorkingMemory.from_prompt(clean_anchor_prompt, mounted_brains=self.mounted_brains)
            gate = MetacognitiveGate(self.config.gate)
            if self._thalamus is not None:
                self._thalamus.reset_turn()
            session_key = _session_dedup_key(profile, raw_messages, first_user_text)
            sys_key = _stable_sys_key(profile, raw_messages)
            non_sys_count = sum(1 for m in raw_messages if m.get("role") not in {"system", "developer"})
            is_post_compaction = _is_post_compaction_message(first_user_text)
            is_compaction_summarizer = _is_compaction_summarizer_request(req_body, raw_messages, first_user_text)
            if is_post_compaction:
                inherited = _SESSION_DEDUP.resolve_compacted_key(sys_key)
                if inherited:
                    session_key = inherited
                session_verbs = _SESSION_DEDUP.hydrate_gate(session_key, gate)
                _SESSION_DEDUP.bind_sys_key(sys_key, session_key)
            elif non_sys_count <= 1:
                if _SESSION_DEDUP.should_preserve_retry(session_key):
                    session_verbs = _SESSION_DEDUP.hydrate_gate(session_key, gate)
                else:
                    _SESSION_DEDUP.reset_key(session_key)
                    session_verbs = set()
                if not is_compaction_summarizer:
                    _SESSION_DEDUP.bind_sys_key(sys_key, session_key)
            else:
                session_verbs = _SESSION_DEDUP.hydrate_gate(session_key, gate)
                _SESSION_DEDUP.bind_sys_key(sys_key, session_key)
            monitor = SubconsciousMonitor(
                self.config.monitor,
                bridge,
                top_k=self.config.locira.subconscious_top_k,
            )
            enable_verbs = (self.arm in {2, 3, 4}) and not is_compaction_summarizer
            enable_subconscious = (self.arm in {3, 4}) and not is_compaction_summarizer
            enable_upfront = bool(self.config.proxy.enable_upfront_in_proxy) and self.config.locira.upfront_top_k > 0
            hide_xml = bool(self.config.proxy.hide_injected_xml_downstream)
            injection_style = (self.config.proxy.injection_style or "inner_voice").lower()
            inner_voice_prompt_mode = (self.config.proxy.inner_voice_prompt_mode or "standard").lower()
            emit_injected_downstream = (
                bool(self.config.proxy.echo_inner_voice_downstream)
                if injection_style == "inner_voice"
                else (not hide_xml)
            )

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
                gate.mark_delivered(cm.brain, cm.id, cm.summary, cm.summary)
                _SESSION_DEDUP.record_delivered(session_key, cm.brain, cm.id, cm.summary, cm.summary)

            wm_json = wm.compact_json() if self.arm in {2, 3, 4} else ""
            callosa_block = build_proxy_conditioning_block(
                arm=self.arm,
                wm_json=wm_json,
                upfront_brief=upfront_brief,
                council_notes=council_notes,
                injection_style=injection_style,
                inner_voice_prompt_mode=inner_voice_prompt_mode,
            )
            base_messages = inject_callosa_system_context(raw_messages, callosa_block)

            # After system prompt is serialized (preserving KV cache across turns), enrich anchors from latest user turn.
            if prompt_text and prompt_text != first_user_text:
                latest_clean = _clean_prompt_for_anchors(prompt_text)
                for ent in extract_entities(latest_clean, limit=self.config.monitor.max_entity_anchors):
                    if ent.lower() not in [e.lower() for e in wm.entity_anchors]:
                        wm.entity_anchors.insert(0, ent)
                wm.entity_anchors = wm.entity_anchors[: self.config.monitor.max_entity_anchors]

            max_segments = 1 + (self.config.verbs.max_conscious_calls if enable_verbs else 0) + (
                self.config.gate.max_subconscious_interrupts if enable_subconscious else 0
            )

            cont_mode = (self.config.proxy.continuation_mode or "auto").lower()
            use_prefix = cont_mode in {"auto", "prefix"}
            use_cache_prompt = bool(self.config.proxy.cache_prompt)
            want_usage = "stream_options" not in req_body

            deduped_verbs_this_turn: set[str] = set()
            clause_index = 0
            chunk_id_ref = f"chatcmpl-{request_id}"
            created_ref = int(time.time())
            code_tracker = CodeContextTracker()

            async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                for seg_idx in range(max_segments):
                    pending_injection_text: str | None = None
                    code_tracker.reset()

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
                        if want_usage and "stream_options" not in upstream_body:
                            upstream_body["stream_options"] = {"include_usage": True}

                        segment_reasoning = ""
                        code_tracker.reset()
                        in_reasoning = True
                        saw_output_phase = False
                        saw_tool_call = False
                        remaining_echo_prefix = accumulated_reasoning if (seg_idx > 0 and use_prefix) else ""
                        retry_without_prefix = False
                        seg_usage = None
                        seg_recorded = False

                        async with client.stream("POST", upstream_url, headers=headers, json=upstream_body) as resp:
                            if resp.status_code in {400, 422} and (
                                (cont_mode == "auto" and (use_prefix or use_cache_prompt)) or want_usage
                            ):
                                if cont_mode == "auto" and (use_prefix or use_cache_prompt):
                                    use_prefix = False
                                    use_cache_prompt = False
                                    bounded_fallbacks += 1
                                want_usage = False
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

                            async def _run_bg_scan(
                                clause_text: str,
                                tok_off: int,
                            ) -> tuple[str, int, str, list[Candidate], float]:
                                q_t, cands, lat_ms = await monitor.scan_clause(clause_text, wm)
                                return clause_text, tok_off, q_t, cands, lat_ms

                            pending_scan: asyncio.Task[tuple[str, int, str, list[Candidate], float]] | None = None
                            queued_clause: tuple[str, int] | None = None
                            deferred_winner: tuple[Candidate | None, ThalamusDecision | None] | None = None
                            deferred_at_tokens = 0

                            async def _commit_intuition(
                                winner: Candidate | None,
                                t_dec: ThalamusDecision | None = None,
                            ) -> None:
                                nonlocal intuitions_count, pending_injection_text
                                # Handle Tier 2 WRAP_UP nudge without recording a fake delivered memory.
                                if t_dec is not None and t_dec.wrap_up_nudge:
                                    intuitions_count += 1
                                    pending_injection_text = f"\n\n{t_dec.wrap_up_nudge}"
                                    gate.last_interrupt_token = estimate_tokens(accumulated_reasoning + pending_injection_text)
                                    await _emit_proxy(
                                        self.on_event,
                                        "intuition",
                                        {
                                            "request_id": request_id,
                                            "profile": profile,
                                            "kind": "wrap_up",
                                            "reason": t_dec.reason,
                                            "wrap_up_nudge": t_dec.wrap_up_nudge,
                                        },
                                    )
                                    return
                                if winner is None:
                                    return
                                winner_item = winner.item
                                intuitions_count += 1
                                wm.record_memory(winner_item, channel="subconscious")
                                _SESSION_DEDUP.record_delivered(
                                    session_key,
                                    winner_item.brain,
                                    winner_item.id,
                                    winner_item.title,
                                    winner_item.content,
                                )
                                _SESSION_DEDUP.record_intuition(session_key)
                                if injection_style == "inner_voice":
                                    iv_fmt = (getattr(self.config.proxy, "inner_voice_format", "raw") or "raw").lower()
                                    if t_dec is not None and t_dec.distilled_whisper:
                                        top_link = bridge.get_top_linked_neighbor(winner_item.id)
                                        linked_hint = (top_link[0], top_link[2]) if top_link else None
                                        thought = format_distilled_inner_voice(
                                            t_dec.distilled_whisper,
                                            winner_item.id,
                                            linked_hint=linked_hint,
                                            cue_mode=inner_voice_prompt_mode,
                                        )
                                        cue = ""
                                    elif (t_dec is not None and t_dec.extra.get("literal_fallback_used")) or iv_fmt == "conversational":
                                        top_link = bridge.get_top_linked_neighbor(winner_item.id)
                                        linked_hint = (top_link[0], top_link[2]) if top_link else None
                                        thought, cue = format_intuition_inner_voice(
                                            winner_item,
                                            max_tokens=self.config.gate.whisper_max_tokens,
                                            cue_mode=inner_voice_prompt_mode,
                                            linked_hint=linked_hint,
                                            conversational=True,
                                        )
                                    else:
                                        thought, cue = format_intuition_inner_voice(
                                            winner_item,
                                            max_tokens=self.config.gate.whisper_max_tokens,
                                            cue_mode=inner_voice_prompt_mode,
                                            has_links=bridge.has_neighbors(winner_item.id),
                                        )
                                    pending_injection_text = f"\n\n{thought} {cue}" if cue else f"\n\n{thought}"
                                else:
                                    intuition_block = format_intuition_block(
                                        winner_item,
                                        max_tokens=self.config.gate.whisper_max_tokens,
                                    )
                                    pending_injection_text = (
                                        f"\n{intuition_block}\n\n"
                                        f"Weighing memory #{winner_item.id} above against the current task, "
                                    )
                                gate.last_interrupt_token = estimate_tokens(accumulated_reasoning + pending_injection_text)
                                bridge.fire_telemetry(
                                    "intuition",
                                    {"id": winner_item.id, "region": winner_item.region},
                                )
                                ev_payload: dict[str, Any] = {
                                    "request_id": request_id,
                                    "profile": profile,
                                    "memory_id": winner_item.id,
                                    "brain": winner_item.brain,
                                    "region": winner_item.region,
                                    "badge": winner_item.epistemic_badge(),
                                    "title": winner_item.title,
                                    "normalized_ratio": round(winner.normalized_ratio, 3),
                                }
                                if t_dec is not None:
                                    ev_payload["reason"] = t_dec.reason
                                    ev_payload["thalamus_mode"] = t_dec.mode
                                await _emit_proxy(self.on_event, "intuition", ev_payload)

                            async def _harvest_scan(
                                scan_task: asyncio.Task[tuple[str, int, str, list[Candidate], float]],
                            ) -> tuple[Candidate | None, ThalamusDecision | None]:
                                nonlocal clause_index, scans_count
                                clause_text, tok_off, q_t, cands, lat_ms = await scan_task
                                clause_index += 1
                                scans_count += 1
                                decision = gate.evaluate(
                                    candidates=cands,
                                    wm=wm,
                                    current_token_offset=tok_off,
                                    scan_latency_ms=lat_ms,
                                )
                                scan_payload: dict[str, Any] = {
                                    "request_id": request_id,
                                    "profile": profile,
                                    "clause_index": clause_index,
                                    "clause": clause_text,
                                    "grounded_query": q_t,
                                    "latency_ms": round(lat_ms, 3),
                                    "decision": decision.reason,
                                    "top_ratio": round(decision.winner.normalized_ratio, 3) if decision.winner else 0.0,
                                    "top_id": decision.winner.item.id if decision.winner else None,
                                    "top_title": decision.winner.item.title if decision.winner else None,
                                    "top_region": decision.winner.item.region if decision.winner else None,
                                    "top_brain": decision.winner.item.brain if decision.winner else None,
                                }
                                t_dec: ThalamusDecision | None = None
                                if self._thalamus is not None:
                                    t_cands = [
                                        ThalamusCandidateInput(
                                            memory_id=c.item.id,
                                            brain=c.item.brain,
                                            region=c.item.region,
                                            title=c.item.title,
                                            content=c.item.content,
                                            normalized_ratio=float(c.normalized_ratio),
                                            raw_ref=c,
                                        )
                                        for c in cands
                                    ]
                                    h_win = (
                                        ThalamusCandidateInput(
                                            memory_id=decision.winner.item.id,
                                            brain=decision.winner.item.brain,
                                            region=decision.winner.item.region,
                                            title=decision.winner.item.title,
                                            content=decision.winner.item.content,
                                            normalized_ratio=float(decision.winner.normalized_ratio),
                                            raw_ref=decision.winner,
                                        )
                                        if decision.winner is not None
                                        else None
                                    )
                                    t_dec = await self._thalamus.evaluate_async(
                                        task_goal=prompt_text or first_user_text,
                                        clause=clause_text,
                                        candidates=t_cands,
                                        heuristic_fire=decision.fire,
                                        heuristic_reason=decision.reason,
                                        heuristic_winner=h_win,
                                        clause_index=clause_index,
                                    )
                                    scan_payload.update(t_dec.to_telemetry())

                                attribution.log_event(request_id, "subconscious_scan", scan_payload)
                                await _emit_proxy(self.on_event, "subconscious_scan", scan_payload)

                                if t_dec is not None and self._thalamus is not None and self._thalamus.config.mode in {"tier1", "tier2", "cascade"}:
                                    if t_dec.fire and t_dec.wrap_up_nudge:
                                        return (t_dec.winner.raw_ref if t_dec.winner is not None else None), t_dec
                                    if t_dec.fire and t_dec.winner is not None and t_dec.winner.raw_ref is not None:
                                        return t_dec.winner.raw_ref, t_dec
                                    return None, t_dec

                                if decision.fire and decision.winner is not None:
                                    return decision.winner, t_dec
                                return None, t_dec

                            def _maybe_start_scan(clause_text: str, tok_off: int) -> None:
                                nonlocal pending_scan, queued_clause
                                if pending_scan is None:
                                    pending_scan = asyncio.create_task(_run_bg_scan(clause_text, tok_off))
                                else:
                                    queued_clause = (clause_text, tok_off)

                            try:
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

                                    cu = _extract_chunk_usage(chunk)
                                    if cu is not None and (seg_usage is None or cu["source"] == "usage"):
                                        seg_usage = cu

                                    choices = chunk.get("choices") or []
                                    if not choices:
                                        # Hold usage-only chunks so we emit one aggregated usage chunk at completion
                                        if "usage" in chunk:
                                            continue
                                        yield chunk
                                        continue
                                    c0 = choices[0]
                                    delta = c0.get("delta") or {}
                                    if c0.get("finish_reason"):
                                        last_finish_reason = c0["finish_reason"]

                                    reasoning_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                    content_tok = delta.get("content") or ""
                                    tool_calls_delta = delta.get("tool_calls")

                                    was_in_reasoning = in_reasoning and not saw_output_phase
                                    if tool_calls_delta:
                                        _record_tool_call_deltas(seen_tool_calls, seg_idx, tool_calls_delta)
                                        in_reasoning = False
                                        saw_output_phase = True
                                        saw_tool_call = True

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
                                            elif "[THINK]" in content_tok or "[THINK]" in segment_reasoning:
                                                if "[/THINK]" in content_tok:
                                                    pre, _post = content_tok.split("[/THINK]", 1)
                                                    reasoning_tok = pre.replace("[THINK]", "")
                                                    in_reasoning = False
                                                    saw_output_phase = True
                                                else:
                                                    reasoning_tok = content_tok.replace("[THINK]", "")
                                            elif "[/THINK]" in content_tok:
                                                pre, _post = content_tok.split("[/THINK]", 1)
                                                reasoning_tok = pre
                                                in_reasoning = False
                                                saw_output_phase = True
                                            else:
                                                in_reasoning = False
                                                saw_output_phase = True
                                        else:
                                            in_reasoning = False
                                            saw_output_phase = True

                                    if saw_output_phase or not in_reasoning:
                                        if saw_tool_call:
                                            deferred_winner = None
                                            queued_clause = None
                                            if pending_scan is not None:
                                                stask = pending_scan
                                                pending_scan = None
                                                if not stask.done():
                                                    stask.cancel()
                                            yield chunk
                                            continue
                                        if was_in_reasoning:
                                            if deferred_winner is not None:
                                                if not code_tracker.in_code:
                                                    dw_cand, dw_tdec = deferred_winner
                                                    await _commit_intuition(dw_cand, dw_tdec)
                                                    deferred_winner = None
                                                    break
                                                deferred_winner = None
                                            elif pending_scan is not None:
                                                stask = pending_scan
                                                pending_scan = None
                                                try:
                                                    await asyncio.wait_for(asyncio.shield(stask), timeout=0.35)
                                                    winner, w_tdec = await _harvest_scan(stask)
                                                    if (winner is not None or (w_tdec is not None and w_tdec.wrap_up_nudge)) and not code_tracker.in_code:
                                                        await _commit_intuition(winner, w_tdec)
                                                        break
                                                except (asyncio.TimeoutError, asyncio.CancelledError):
                                                    stask.cancel()
                                                except Exception:
                                                    pass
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

                                        prose_tok, saw_code = code_tracker.feed_prose(reasoning_tok)
                                        now_in_code = code_tracker.in_code
                                        segment_reasoning += reasoning_tok
                                        accumulated_reasoning += reasoning_tok
                                        yield out_chunk

                                        # Non-blockingly commit a deferred intuition or harvest a finished scan
                                        if deferred_winner is not None:
                                            allow_nl = (estimate_tokens(accumulated_reasoning) - deferred_at_tokens) >= 120
                                            if not now_in_code and at_safe_injection_boundary(
                                                segment_reasoning, allow_newline_fallback=allow_nl
                                            ):
                                                dw_cand, dw_tdec = deferred_winner
                                                await _commit_intuition(dw_cand, dw_tdec)
                                                deferred_winner = None
                                                break
                                        elif pending_scan is not None and pending_scan.done():
                                            stask = pending_scan
                                            pending_scan = None
                                            winner: Candidate | None = None
                                            w_tdec: ThalamusDecision | None = None
                                            try:
                                                winner, w_tdec = await _harvest_scan(stask)
                                            except Exception:
                                                pass
                                            if winner is not None or (w_tdec is not None and w_tdec.wrap_up_nudge):
                                                if not now_in_code and at_safe_injection_boundary(segment_reasoning):
                                                    await _commit_intuition(winner, w_tdec)
                                                    break
                                                deferred_winner = (winner, w_tdec)
                                                deferred_at_tokens = estimate_tokens(accumulated_reasoning)
                                                queued_clause = None
                                            elif queued_clause is not None and not now_in_code:
                                                q_clause, q_off = queued_clause
                                                queued_clause = None
                                                if gate.can_fire_now(q_off)[0]:
                                                    pending_scan = asyncio.create_task(_run_bg_scan(q_clause, q_off))

                                        # 1. Check conscious <brain .../> or inline [walk #id] / [recall "..."] verb inside reasoning stream
                                        if enable_verbs and conscious_calls < self.config.verbs.max_conscious_calls:
                                            raw_verb = _detect_newly_completed_verb(segment_reasoning, reasoning_tok)
                                            if raw_verb:
                                                verb = parse_verb_tag(raw_verb)
                                                if verb is not None:
                                                    verb_sig = f"{verb.op}:{json.dumps(verb.attrs, sort_keys=True)}"
                                                    if verb.op != "scratchpad" and verb_sig in session_verbs and verb_sig in deduped_verbs_this_turn:
                                                        continue
                                                    conscious_calls += 1
                                                    if verb.op == "scratchpad":
                                                        wm.apply_scratchpad(
                                                            action=verb.attrs.get("action", "set"),
                                                            key=verb.attrs.get("key", "note"),
                                                            value=verb.attrs.get("value", ""),
                                                        )
                                                        items = []
                                                        note = f"updated {verb.attrs.get('key', 'note')}"
                                                        if injection_style == "inner_voice":
                                                            mem_block, cue = format_mem_inner_voice("scratchpad", [], note=note)
                                                            pending_injection_text = f"\n\n{mem_block}\n\n{cue}" if cue else f"\n\n{mem_block}"
                                                        else:
                                                            mem_block = f'<mem op="scratchpad">{note}</mem>'
                                                            cue = "Using the updated scratchpad note above, "
                                                            pending_injection_text = f"\n{mem_block}\n\n{cue}"
                                                    elif verb_sig in session_verbs:
                                                        deduped_verbs_this_turn.add(verb_sig)
                                                        items = []
                                                        note = "dedup"
                                                        if injection_style == "inner_voice":
                                                            mem_block, cue = format_mem_inner_voice("dedup", [], note=note)
                                                            pending_injection_text = f"\n\n{mem_block}\n\n{cue}" if cue else f"\n\n{mem_block}"
                                                        else:
                                                            mem_block = (
                                                                '<mem op="dedup">Already retrieved earlier in this session; '
                                                                "continue reasoning without repeating this lookup.</mem>"
                                                            )
                                                            cue = "Skipping that duplicate lookup and continuing my analysis: "
                                                            pending_injection_text = f"\n{mem_block}\n\n{cue}"
                                                    else:
                                                        session_verbs.add(verb_sig)
                                                        _SESSION_DEDUP.record_verb(session_key, verb_sig)
                                                        items, note = await bridge.execute_verb(verb, default_brains=self.mounted_brains)
                                                        for it in items:
                                                            wm.record_memory(it, channel="conscious")
                                                            gate.mark_delivered(it.brain, it.id, it.title, it.content)
                                                            _SESSION_DEDUP.record_delivered(
                                                                session_key, it.brain, it.id, it.title, it.content
                                                            )
                                                        if injection_style == "inner_voice":
                                                            mem_block, cue = format_mem_inner_voice(
                                                                op=verb.op,
                                                                items=items,
                                                                note=note,
                                                                max_tokens=self.config.verbs.mem_max_tokens,
                                                                small_model_safe=self.config.verbs.small_model_safe,
                                                            )
                                                            pending_injection_text = f"\n\n{mem_block}\n\n{cue}" if cue else f"\n\n{mem_block}"
                                                        else:
                                                            mem_block = format_mem_block(
                                                                op=verb.op,
                                                                items=items,
                                                                note=note,
                                                                max_tokens=self.config.verbs.mem_max_tokens,
                                                                small_model_safe=self.config.verbs.small_model_safe,
                                                            )
                                                            cue = "Using the memory lookup above, "
                                                            pending_injection_text = f"\n{mem_block}\n\n{cue}"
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
                                                    deferred_winner = None
                                                    break

                                        # 2. Schedule non-blocking subconscious monitor clause scan (1-slot coalesced)
                                        if enable_subconscious:
                                            if saw_code:
                                                monitor.discard_buffer()
                                            if prose_tok and not now_in_code and deferred_winner is None:
                                                clause = monitor.push_chunk(prose_tok)
                                                if clause and not is_code_like_clause(clause):
                                                    tok_offset = estimate_tokens(accumulated_reasoning)
                                                    if gate.can_fire_now(tok_offset)[0]:
                                                        _maybe_start_scan(clause, tok_offset)
                                    else:
                                        yield chunk

                                if pending_injection_text is None and not saw_output_phase and last_finish_reason != "length":
                                    if deferred_winner is not None and not code_tracker.in_code:
                                        dw_cand, dw_tdec = deferred_winner
                                        await _commit_intuition(dw_cand, dw_tdec)
                                        deferred_winner = None
                                    elif pending_scan is not None:
                                        stask = pending_scan
                                        pending_scan = None
                                        try:
                                            await asyncio.wait_for(asyncio.shield(stask), timeout=0.35)
                                            winner, w_tdec = await _harvest_scan(stask)
                                            if (winner is not None or (w_tdec is not None and w_tdec.wrap_up_nudge)) and not code_tracker.in_code:
                                                await _commit_intuition(winner, w_tdec)
                                        except (asyncio.TimeoutError, asyncio.CancelledError):
                                            stask.cancel()
                                        except Exception:
                                            pass
                            finally:
                                if pending_scan is not None and not pending_scan.done():
                                    pending_scan.cancel()
                                    try:
                                        await pending_scan
                                    except (asyncio.CancelledError, Exception):
                                        pass

                        if not retry_without_prefix:
                            acc.record_segment(seg_usage, fallback_reasoning_text=segment_reasoning if seg_usage is None else "")
                            seg_recorded = True
                            break

                    if pending_injection_text is not None:
                        accumulated_reasoning += pending_injection_text
                        if emit_injected_downstream:
                            yield _make_chunk(
                                chunk_id_ref,
                                created_ref,
                                model_ref,
                                {"reasoning_content": pending_injection_text, "reasoning": pending_injection_text},
                            )
                        monitor.reset()
                        continue

                    break

            if acc.saw_usage:
                yield {
                    "id": chunk_id_ref,
                    "object": "chat.completion.chunk",
                    "created": created_ref,
                    "model": model_ref,
                    "choices": [],
                    "usage": acc.to_openai_usage(),
                }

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
                    "tool_calls_count": len(seen_tool_calls),
                    "prefix_resumes": prefix_resumes,
                    "bounded_fallbacks": bounded_fallbacks,
                    "finish_reason": last_finish_reason or "stop",
                    "trace_path": str(attribution.trace_path(request_id)),
                    **acc.to_event_fields(),
                },
            )
            _SESSION_DEDUP.record_finish_reason(session_key, last_finish_reason or "stop")
            emitted_complete = True
        except Exception as exc:
            had_error = True
            await _emit_proxy(
                self.on_event,
                "proxy_request_error",
                {"request_id": request_id, "profile": profile, "error": str(exc)},
            )
            raise
        finally:
            if (
                not emitted_complete
                and not had_error
                and (
                    scans_count > 0
                    or intuitions_count > 0
                    or conscious_calls > 0
                    or acc.saw_usage
                    or accumulated_reasoning
                )
            ):
                try:
                    if not seg_recorded and (seg_usage is not None or segment_reasoning):
                        acc.record_segment(
                            seg_usage,
                            fallback_reasoning_text=segment_reasoning if seg_usage is None else "",
                        )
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
                            "tool_calls_count": len(seen_tool_calls),
                            "prefix_resumes": prefix_resumes,
                            "bounded_fallbacks": bounded_fallbacks,
                            "finish_reason": last_finish_reason or "aborted",
                            "aborted": True,
                            "trace_path": str(attribution.trace_path(request_id)),
                            **acc.to_event_fields(),
                        },
                    )
                    if session_key:
                        _SESSION_DEDUP.record_finish_reason(session_key, "aborted")
                    emitted_complete = True
                except BaseException:
                    pass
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
        accumulated_gen = ""
        model_ref = model
        emitted_complete = False
        had_error = False
        session_key = ""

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
            if self._thalamus is not None:
                self._thalamus.reset_turn()
            monitor = SubconsciousMonitor(self.config.monitor, bridge, top_k=self.config.locira.subconscious_top_k)

            enable_verbs = self.arm in {2, 3, 4}
            enable_subconscious = self.arm in {3, 4}
            hide_xml = bool(self.config.proxy.hide_injected_xml_downstream)
            injection_style = (self.config.proxy.injection_style or "inner_voice").lower()
            inner_voice_prompt_mode = (self.config.proxy.inner_voice_prompt_mode or "standard").lower()
            emit_injected_downstream = (
                bool(self.config.proxy.echo_inner_voice_downstream)
                if injection_style == "inner_voice"
                else (not hide_xml)
            )
            max_segments = 1 + (self.config.verbs.max_conscious_calls if enable_verbs else 0) + (
                self.config.gate.max_subconscious_interrupts if enable_subconscious else 0
            )

            accumulated_gen = ""
            turn_verbs: set[str] = set()
            deduped_verbs_this_turn: set[str] = set()
            in_think = "<think>" in base_prompt and "</think>" not in base_prompt.split("<think>")[-1]
            chunk_id_ref = f"cmpl-{request_id}"
            created_ref = int(time.time())
            model_ref = model
            code_tracker = CodeContextTracker()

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
                    code_tracker.reset()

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
                                raw_verb = _detect_newly_completed_verb(seg_text, tok)
                                if raw_verb:
                                    verb = parse_verb_tag(raw_verb)
                                    if verb is not None:
                                        verb_sig = f"{verb.op}:{json.dumps(verb.attrs, sort_keys=True)}"
                                        if verb.op != "scratchpad" and verb_sig in turn_verbs and verb_sig in deduped_verbs_this_turn:
                                            continue
                                        conscious_calls += 1
                                        if verb.op != "scratchpad" and verb_sig in turn_verbs:
                                            deduped_verbs_this_turn.add(verb_sig)
                                            items = []
                                            note = "dedup"
                                            if injection_style == "inner_voice":
                                                mem_block, cue = format_mem_inner_voice("dedup", [], note=note)
                                                pending_injection = f"\n\n{mem_block}\n\n{cue}" if cue else f"\n\n{mem_block}"
                                            else:
                                                mem_block = (
                                                    '<mem op="dedup">Already retrieved earlier in this session; '
                                                    "continue reasoning without repeating this lookup.</mem>"
                                                )
                                                cue = "Skipping that duplicate lookup and continuing my analysis: "
                                                pending_injection = f"\n{mem_block}\n\n{cue}"
                                        else:
                                            if verb.op != "scratchpad":
                                                turn_verbs.add(verb_sig)
                                            items, note = await bridge.execute_verb(verb, default_brains=self.mounted_brains)
                                            for it in items:
                                                wm.record_memory(it, channel="conscious")
                                                gate.mark_delivered(it.brain, it.id, it.title)
                                            if injection_style == "inner_voice":
                                                mem_block, cue = format_mem_inner_voice(
                                                    op=verb.op,
                                                    items=items,
                                                    note=note,
                                                    max_tokens=self.config.verbs.mem_max_tokens,
                                                    small_model_safe=self.config.verbs.small_model_safe,
                                                )
                                                pending_injection = f"\n\n{mem_block}\n\n{cue}" if cue else f"\n\n{mem_block}"
                                            else:
                                                mem_block = format_mem_block(
                                                    op=verb.op,
                                                    items=items,
                                                    note=note,
                                                    max_tokens=self.config.verbs.mem_max_tokens,
                                                    small_model_safe=self.config.verbs.small_model_safe,
                                                )
                                                cue = "Using the memory lookup above, "
                                                pending_injection = f"\n{mem_block}\n\n{cue}"
                                        await _emit_proxy(
                                            self.on_event,
                                            "conscious_verb",
                                            {"request_id": request_id, "profile": profile, "op": verb.op, "items": [{"id": i.id, "brain": i.brain, "region": i.region, "title": i.title} for i in items]},
                                        )
                                        break

                            if in_think and enable_subconscious:
                                clean_tok = tok.replace("<think>", "")
                                prose_tok, saw_code = code_tracker.feed_prose(clean_tok)
                                now_in_code = code_tracker.in_code
                                if saw_code:
                                    monitor.discard_buffer()
                                clause = (
                                    monitor.push_chunk(prose_tok)
                                    if (prose_tok and not now_in_code)
                                    else None
                                )
                                if clause and not is_code_like_clause(clause) and at_safe_injection_boundary(seg_text):
                                    tok_offset = estimate_tokens(accumulated_gen)
                                    can_fire_now, _ = gate.can_fire_now(tok_offset)
                                    if can_fire_now:
                                        q_t, cands, lat_ms = await monitor.scan_clause(clause, wm)
                                        scans_count += 1
                                        decision = gate.evaluate(cands, wm, tok_offset, lat_ms)
                                        scan_payload: dict[str, Any] = {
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
                                        t_dec: ThalamusDecision | None = None
                                        if self._thalamus is not None:
                                            t_cands = [
                                                ThalamusCandidateInput(
                                                    memory_id=c.item.id,
                                                    brain=c.item.brain,
                                                    region=c.item.region,
                                                    title=c.item.title,
                                                    content=c.item.content,
                                                    normalized_ratio=float(c.normalized_ratio),
                                                    raw_ref=c,
                                                )
                                                for c in cands
                                            ]
                                            h_win = (
                                                ThalamusCandidateInput(
                                                    memory_id=decision.winner.item.id,
                                                    brain=decision.winner.item.brain,
                                                    region=decision.winner.item.region,
                                                    title=decision.winner.item.title,
                                                    content=decision.winner.item.content,
                                                    normalized_ratio=float(decision.winner.normalized_ratio),
                                                    raw_ref=decision.winner,
                                                )
                                                if decision.winner is not None
                                                else None
                                            )
                                            t_dec = await self._thalamus.evaluate_async(
                                                task_goal=base_prompt[-300:],
                                                clause=clause,
                                                candidates=t_cands,
                                                heuristic_fire=decision.fire,
                                                heuristic_reason=decision.reason,
                                                heuristic_winner=h_win,
                                                clause_index=scans_count,
                                            )
                                            scan_payload.update(t_dec.to_telemetry())
                                        attribution.log_event(request_id, "subconscious_scan", scan_payload)
                                        await _emit_proxy(self.on_event, "subconscious_scan", scan_payload)

                                        th_active = (
                                            t_dec is not None
                                            and self._thalamus is not None
                                            and self._thalamus.config.mode in {"tier1", "tier2", "cascade"}
                                        )
                                        if th_active and t_dec is not None and t_dec.fire and t_dec.wrap_up_nudge:
                                            intuitions_count += 1
                                            pending_injection = f"\n\n{t_dec.wrap_up_nudge}"
                                            gate.last_interrupt_token = estimate_tokens(accumulated_gen + pending_injection)
                                            await _emit_proxy(
                                                self.on_event,
                                                "intuition",
                                                {
                                                    "request_id": request_id,
                                                    "profile": profile,
                                                    "kind": "wrap_up",
                                                    "reason": t_dec.reason,
                                                    "wrap_up_nudge": t_dec.wrap_up_nudge,
                                                },
                                            )
                                            break

                                        winner_cand: Candidate | None = None
                                        if th_active and t_dec is not None:
                                            if t_dec.fire and t_dec.winner is not None and t_dec.winner.raw_ref is not None:
                                                winner_cand = t_dec.winner.raw_ref
                                        elif decision.fire and decision.winner is not None:
                                            winner_cand = decision.winner

                                        if winner_cand is not None:
                                            winner_item = winner_cand.item
                                            intuitions_count += 1
                                            wm.record_memory(winner_item, channel="subconscious")
                                            if injection_style == "inner_voice":
                                                iv_fmt = (getattr(self.config.proxy, "inner_voice_format", "raw") or "raw").lower()
                                                if t_dec is not None and t_dec.distilled_whisper:
                                                    top_link = bridge.get_top_linked_neighbor(winner_item.id)
                                                    linked_hint = (top_link[0], top_link[2]) if top_link else None
                                                    thought = format_distilled_inner_voice(
                                                        t_dec.distilled_whisper,
                                                        winner_item.id,
                                                        linked_hint=linked_hint,
                                                        cue_mode=inner_voice_prompt_mode,
                                                    )
                                                    cue = ""
                                                elif (t_dec is not None and t_dec.extra.get("literal_fallback_used")) or iv_fmt == "conversational":
                                                    top_link = bridge.get_top_linked_neighbor(winner_item.id)
                                                    linked_hint = (top_link[0], top_link[2]) if top_link else None
                                                    thought, cue = format_intuition_inner_voice(
                                                        winner_item,
                                                        max_tokens=self.config.gate.whisper_max_tokens,
                                                        cue_mode=inner_voice_prompt_mode,
                                                        linked_hint=linked_hint,
                                                        conversational=True,
                                                    )
                                                else:
                                                    thought, cue = format_intuition_inner_voice(
                                                        winner_item,
                                                        max_tokens=self.config.gate.whisper_max_tokens,
                                                        cue_mode=inner_voice_prompt_mode,
                                                        has_links=bridge.has_neighbors(winner_item.id),
                                                    )
                                                pending_injection = f"\n\n{thought} {cue}" if cue else f"\n\n{thought}"
                                            else:
                                                intuition_block = format_intuition_block(
                                                    winner_item, max_tokens=self.config.gate.whisper_max_tokens
                                                )
                                                pending_injection = (
                                                    f"\n{intuition_block}\n\n"
                                                    f"Weighing memory #{winner_item.id} above against the current task, "
                                                )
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
                        if emit_injected_downstream:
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
            emitted_complete = True
        except Exception:
            had_error = True
            raise
        finally:
            if (
                not emitted_complete
                and not had_error
                and (scans_count > 0 or intuitions_count > 0 or conscious_calls > 0 or accumulated_gen)
            ):
                try:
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
                            "finish_reason": "aborted",
                            "aborted": True,
                            "trace_path": str(attribution.trace_path(request_id)),
                        },
                    )
                    emitted_complete = True
                except BaseException:
                    pass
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
