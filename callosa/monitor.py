from __future__ import annotations

import re
import time
from callosa.config import MonitorConfig
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate
from callosa.working_memory import WorkingMemory

DELIMITER_RE = re.compile(r"[.?!\n;:]\s*$")
_OPEN_SUPPRESS_RE = re.compile(r"<(intuition|mem|brain)\b", re.IGNORECASE)
_CLOSE_INTUITION_RE = re.compile(r"</intuition\s*>", re.IGNORECASE)
_CLOSE_MEM_RE = re.compile(r"</mem\s*>", re.IGNORECASE)
_SELF_CLOSE_TAG_RE = re.compile(r"<(?:mem|brain)\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_PARTIAL_OPEN_RE = re.compile(r"<(?:i(?:n(?:t(?:u(?:i(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?|m(?:e(?:m)?)?|b(?:r(?:a(?:i(?:n)?)?)?)?)?$", re.IGNORECASE)
BOILERPLATE_PREFIXES = (
    "let me think",
    "let's think",
    "okay, let's see",
    "hmm,",
)


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


class SubconsciousMonitor:
    """Watches streamed <think> tokens, flushes discrete clauses, and builds entity-grounded queries."""

    def __init__(self, config: MonitorConfig, bridge: LociraBridge, top_k: int = 6) -> None:
        self.config = config
        self.bridge = bridge
        self.top_k = top_k
        self._buffer: str = ""
        self._suppress_tag: str | None = None
        self._pending_open: str = ""

    def reset(self) -> None:
        self._buffer = ""
        self._suppress_tag = None
        self._pending_open = ""

    def _filter_injected_tags(self, chunk: str) -> str:
        """Strip <intuition>, <mem>, and <brain/> blocks (even when split across chunks)."""
        text = self._pending_open + chunk
        self._pending_open = ""
        kept: list[str] = []

        while text:
            if self._suppress_tag is not None:
                if self._suppress_tag == "intuition":
                    m_close = _CLOSE_INTUITION_RE.search(text)
                    if m_close:
                        text = text[m_close.end() :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 12:
                        self._pending_open = text[-12:]
                    else:
                        self._pending_open = text
                    break
                if self._suppress_tag == "mem":
                    m_close = _CLOSE_MEM_RE.search(text)
                    if m_close:
                        text = text[m_close.end() :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 7:
                        self._pending_open = text[-7:]
                    else:
                        self._pending_open = text
                    break
                if self._suppress_tag == "brain":
                    end_idx = text.find("/>")
                    if end_idx >= 0:
                        text = text[end_idx + 2 :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 2:
                        self._pending_open = text[-2:]
                    else:
                        self._pending_open = text
                    break

            m_open = _OPEN_SUPPRESS_RE.search(text)
            if not m_open:
                m_partial = _PARTIAL_OPEN_RE.search(text)
                if m_partial:
                    kept.append(text[: m_partial.start()])
                    self._pending_open = m_partial.group(0)
                else:
                    kept.append(text)
                break

            kept.append(text[: m_open.start()])
            rest = text[m_open.start() :]
            tag_name = m_open.group(1).lower()
            if tag_name in {"mem", "brain"}:
                m_sc = _SELF_CLOSE_TAG_RE.match(rest)
                if m_sc:
                    text = rest[m_sc.end() :]
                    continue
            self._suppress_tag = tag_name
            text = rest[len(m_open.group(0)) :]

        return "".join(kept)

    def build_grounded_query(self, clause: str, wm: WorkingMemory) -> str:
        anchors = wm.entity_anchors[: self.config.max_entity_anchors]
        if not anchors:
            return clause.strip()
        return f"{clause.strip()} [ctx: {', '.join(anchors)}]"

    def push_chunk(self, chunk: str) -> str | None:
        """Append streamed tokens; return a completed thought clause when flush criteria trigger."""
        clean_chunk = self._filter_injected_tags(chunk)
        if not clean_chunk:
            return None
        self._buffer += clean_chunk
        stripped = self._buffer.strip()
        if not stripped:
            return None
        tok_count = estimate_tokens(stripped)
        if tok_count >= self.config.min_clause_tokens and DELIMITER_RE.search(stripped):
            self._buffer = ""
            return stripped
        if tok_count >= self.config.max_window_tokens:
            self._buffer = ""
            return stripped
        return None

    async def scan_clause(
        self,
        clause: str,
        wm: WorkingMemory,
    ) -> tuple[str, list[Candidate], float]:
        """Run fast CPU scan against Locira for a completed clause."""
        low = clause.strip().lower()
        if any(low == bp or (low.startswith(bp) and len(low) < 28) for bp in BOILERPLATE_PREFIXES):
            return clause, [], 0.0
        q_t = self.build_grounded_query(clause, wm)
        t0 = time.perf_counter()
        candidates = await self.bridge.subconscious_scan(
            query=q_t,
            brains=wm.mounted_brains,
            top_k=self.top_k,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return q_t, candidates, elapsed_ms
